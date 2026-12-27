//! 瞄准引擎主循环（旧版 aim_engine.cpp `run_aim_engine` 的第一性原理移植）。
//!
//! 线程布局（与旧版一致）：
//! - 抓屏线程：`Capture::capture_into` → 发布进双缓冲最新帧槽（FramePipeline）；
//!   抓屏失败（DXGI 错误）时把错误写入共享槽并退出线程；
//! - 主线程（`run`）：前台/光标门控 → 触发键 → 取帧 → 推理 → 瞄准 → 提交位移；
//! - 移动线程：MovementController 内部（2ms tick 细分发送，序号取消）。
//!
//! 每帧语义（与旧版 run_loop 一致）：
//! 1. 门控：前台窗口关键字匹配 且 系统光标隐藏（游戏内）才允许触发；
//! 2. 触发键（TRIGGER_BUTTON）按下；若触发键是左键且中心左键按住/脉冲冷却
//!    未过，则本帧不触发（避免中心左键与开火互相打断）；
//! 3. 后座：左键上升沿启动计时；recoil_down = down × 秒数 × rate/50；
//! 4. key_strafe：触发期间 A/D 异或 → 水平位移补偿（±clamp × mupp）；
//! 5. 有效 FOV：右键按下且 FOV_LIMIT_ADS > 0 → 用 ADS 值；
//! 6. 有瞄准意图（trigger 或 click_trigger）且取到新帧 → 推理 → 选目标 →
//!    中心左键 + 位移；无新帧 → 保持上一帧命令（旧版语义）；
//! 7. 无目标/空闲 → 只保留后座补偿，否则 cancel；松开按住式中心左键；
//! 8. 节拍：FPS_LIMIT > 0 → 精确等待到帧截止（落后则追赶）；= 0 → 不限帧。
//!
//! 状态：1Hz 写 stderr（旧版 Qt 状态栏的终端等价物，见 README“差异”）。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::aim::{self, RecoilState};
use crate::capture::{Capture, CaptureError};
use crate::config::Config;
use crate::frame_pipeline::FramePipeline;
use crate::inference::{InferenceError, Model};
use crate::keys;
use crate::movement::MovementController;
use crate::output::{BackendError, MouseBackend};
use crate::timing::wait_until_precise;
use crate::window::ForegroundGate;

/// 引擎错误。消息面向终端用户（中文）。
#[derive(Debug)]
pub struct EngineError(pub String);

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for EngineError {}

impl From<CaptureError> for EngineError {
    fn from(error: CaptureError) -> Self {
        EngineError(error.to_string())
    }
}

impl From<InferenceError> for EngineError {
    fn from(error: InferenceError) -> Self {
        EngineError(error.to_string())
    }
}

impl From<BackendError> for EngineError {
    fn from(error: BackendError) -> Self {
        EngineError(error.to_string())
    }
}

/// 运行时状态快照：主循环以 1Hz 写入（CLI 的 stderr 状态行与 GUI 的
/// 状态面板同源于它）。
#[derive(Debug, Clone, Default)]
pub struct EngineStatus {
    pub fps: f64,
    pub capture_ms: f64,
    pub preprocess_ms: f64,
    pub run_ms: f64,
    pub postprocess_ms: f64,
    pub move_x: f64,
    pub move_y: f64,
    pub targets: usize,
    pub crosshair_x: f64,
    pub crosshair_y: f64,
    pub recoil_y: f64,
    pub backend: String,
    pub provider: String,
    /// 当前模型输入尺寸（GUI 显示用）。
    pub model_size: u32,
    /// 门控状态：true = 前台窗口匹配且光标隐藏（即真的在游戏内）。
    pub gated: bool,
}

pub struct Engine {
    cfg: Config,
    model: Model,
    backend: Arc<dyn MouseBackend>,
    pipeline: Arc<FramePipeline>,
    movement: MovementController,
    grab_size: i32,
    frame_bytes: usize,
    /// 检测框（模型坐标）→ 帧坐标的缩放：grab_size / model_size。
    coordinate_scale: f64,
    capture_thread: Option<JoinHandle<()>>,
    capture_error: Arc<Mutex<Option<String>>>,
    capture_ms: Arc<AtomicU64>,
    stop_capture: Arc<AtomicBool>,
}

impl Engine {
    /// 创建引擎并启动抓屏线程与移动线程。
    pub fn new(
        cfg: &Config,
        model: Model,
        backend: Arc<dyn MouseBackend>,
    ) -> Result<Engine, EngineError> {
        let grab_size = cfg.grab_size(model.model_size as i32);
        if grab_size <= 0 {
            return Err(EngineError(format!(
                "抓屏区域边长为 0（model_size={}，GRAB_SIZE_SCALE={}）",
                model.model_size, cfg.grab_size_scale
            )));
        }
        let frame_bytes = grab_size as usize * grab_size as usize * 4;
        let coordinate_scale = grab_size as f64 / model.model_size as f64;

        let pipeline = Arc::new(FramePipeline::new(frame_bytes));
        let movement = MovementController::new(cfg.min_move_px, Arc::clone(&backend));

        let capture_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let capture_ms: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
        let stop_capture: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));

        let thread_cfg = cfg.clone();
        let thread_pipeline = Arc::clone(&pipeline);
        let thread_error = Arc::clone(&capture_error);
        let thread_ms = Arc::clone(&capture_ms);
        let thread_stop = Arc::clone(&stop_capture);
        let capture_thread = std::thread::Builder::new()
            .name("capture".to_string())
            .spawn(move || {
                let mut capture = match Capture::new(&thread_cfg, grab_size as u32) {
                    Ok(capture) => capture,
                    Err(error) => {
                        *thread_error.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(format!("抓屏初始化失败：{error}"));
                        return;
                    }
                };
                let mut write_buf = vec![0u8; frame_bytes];
                while !thread_stop.load(Ordering::Relaxed) {
                    let start = Instant::now();
                    match capture.capture_into(&mut write_buf) {
                        Ok(true) => {
                            thread_ms.store(
                                start.elapsed().as_micros() as u64,
                                Ordering::Relaxed,
                            );
                            thread_pipeline.publish(&mut write_buf);
                        }
                        Ok(false) => std::thread::sleep(Duration::from_millis(1)),
                        Err(error) => {
                            *thread_error.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(format!("抓屏失败：{error}"));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| EngineError(format!("启动抓屏线程失败：{e}")))?;

        Ok(Engine {
            cfg: cfg.clone(),
            model,
            backend,
            pipeline,
            movement,
            grab_size,
            frame_bytes,
            coordinate_scale,
            capture_thread: Some(capture_thread),
            capture_error,
            capture_ms,
            stop_capture,
        })
    }

    /// 运行主循环，直到 `stop` 置位或 `run_for` 到期。正常返回前会 join
    /// 两个线程并释放按住的左键；抓屏线程的错误会向上传播。
    ///
    /// `status`：可选的共享状态快照（GUI 读取）；CLI 传 None 用 stderr
    /// 状态行。两者始终同步更新。
    pub fn run(
        &mut self,
        stop: Arc<AtomicBool>,
        run_for: Option<Duration>,
        status: Option<Arc<Mutex<EngineStatus>>>,
    ) -> Result<(), EngineError> {
        let cfg = &self.cfg;
        let mupp = aim::apex_mouse_units_per_screen_pixel(
            cfg.game_sensitivity,
            cfg.game_fov,
            cfg.screen_x,
            cfg.screen_y,
        );
        // 帧节拍（旧版 movement_interval_seconds）：FPS_LIMIT = 0 → 1/200 秒
        // 的节拍但实际不等待（见下方 fps_limit 判断）。
        let frame_interval = Duration::from_secs_f64(if cfg.fps_limit > 0.0 {
            1.0 / cfg.fps_limit
        } else {
            1.0 / 200.0
        });

        let mut gate = ForegroundGate::new(&cfg.foreground_window_keyword);
        let mut recoil = RecoilState::new();
        let mut frame_buf = vec![0u8; self.frame_bytes];
        let mut input_buf: Vec<f32> = Vec::new();

        let mut center_click_hold_down = false;
        let mut center_click_last_at: Option<Instant> = None;
        let mut center_click_click_until: Option<Instant> = None;
        let mut movement_was_down = false;
        let mut next_frame_deadline = Instant::now() + frame_interval;

        let started = Instant::now();
        let mut last_report = Instant::now();
        let mut report_window_start = Instant::now();
        let mut frames_since_report: u64 = 0;
        let mut last_target_count = 0usize;
        let mut last_crosshair = (0.0f64, 0.0f64);
        // 每帧循环顶部由 recoil.update 无条件赋值，无需初值。
        let mut last_recoil_down: f64;
        // 每帧循环顶部无条件赋值（gated 计算之后），无需初值。
        let mut last_gated: bool;

        loop {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if let Some(limit) = run_for {
                if started.elapsed() >= limit {
                    break;
                }
            }

            let loop_start = Instant::now();

            // 抓屏线程错误（改进：旧版要等 join 后才重新抛出；此处每帧轮询，
            // 出错立即退出，避免“盲跑”到停止条件）。
            if let Some(error) = self.take_capture_error() {
                self.join_threads();
                return Err(EngineError(error));
            }

            let foreground_allowed = gate.foreground_matches();
            let cursor_hidden = ForegroundGate::cursor_hidden();
            let gated = foreground_allowed && cursor_hidden;
            last_gated = gated;

            let trigger = gated
                && self.backend.button_down(&cfg.trigger_button)
                && !(cfg.trigger_button == "left"
                    && (center_click_hold_down
                        || center_click_click_until
                            .is_some_and(|until| loop_start < until)));
            let click_trigger =
                gated && self.backend.button_down(&cfg.trigger_button1);
            let recoil_left_down = gated && self.backend.button_down("left");
            let recoil_right_down = gated && self.backend.button_down("right");

            last_recoil_down = recoil.update(
                recoil_left_down,
                recoil_right_down,
                cfg,
                loop_start,
            );

            // key_strafe：触发期间按 A/D → 水平位移补偿（旧版语义）。
            let mut key_strafe_dx = 0.0;
            if cfg.key_strafe_mouse_enabled && trigger {
                let a_down = crate::output::win32_key_down(keys::key_name_to_vk("a"));
                let d_down = crate::output::win32_key_down(keys::key_name_to_vk("d"));
                if a_down ^ d_down {
                    key_strafe_dx =
                        if a_down { 1.0 } else { -1.0 } * cfg.key_strafe_mouse_move_px * mupp;
                }
            }

            let effective_fov_limit = if recoil_right_down && cfg.fov_limit_ads > 0.0 {
                cfg.fov_limit_ads
            } else {
                cfg.fov_limit
            };

            let aiming = trigger || click_trigger;
            let movement_trigger = trigger || (click_trigger && cfg.center_click_aim_enabled);
            let center_click_follow =
                click_trigger && cfg.center_click_aim_enabled && !trigger;

            if aiming {
                if self.pipeline.take(&mut frame_buf) {
                    let center = self.grab_size as f64 / 2.0;
                    let crosshair = aim::find_crosshair_color(
                        &frame_buf,
                        self.grab_size,
                        center,
                        center,
                        cfg,
                    )
                    .unwrap_or((center, center));
                    last_crosshair = crosshair;

                    let detections = self.model.infer(
                        &frame_buf,
                        self.grab_size as u32,
                        &mut input_buf,
                    )?;
                    last_target_count = detections.len();

                    let candidates = aim::build_candidates(
                        &detections,
                        cfg.target,
                        self.coordinate_scale,
                        cfg.post_x,
                        cfg.post_y,
                    );
                    let largest = cfg.target_select == "largest";

                    match aim::select_target(&candidates, crosshair.0, crosshair.1, largest) {
                        Some(index) => {
                            let candidate = candidates[index];

                            // ---- 中心左键（旧版 apply_center_click）----
                            let band =
                                candidate.width * cfg.center_click_width_percent as f64 / 100.0;
                            let inside = (crosshair.0 - candidate.center_x).abs() <= band / 2.0
                                && (crosshair.1 - candidate.center_y).abs()
                                    <= candidate.height / 2.0;
                            let hold_ms = cfg.center_click_hold_ms.clamp(0, 500);
                            if hold_ms == 0 {
                                // 按住式：触发键在目标带内 → 按住左键；出带 → 松开。
                                let should_hold = click_trigger && inside;
                                if should_hold && !center_click_hold_down {
                                    self.backend.set_left(true)?;
                                    center_click_hold_down = true;
                                } else if !should_hold && center_click_hold_down {
                                    self.backend.set_left(false)?;
                                    center_click_hold_down = false;
                                }
                            } else if click_trigger && inside {
                                // 脉冲式：80ms 冷却。
                                let cooled = center_click_last_at.is_none_or(|at| {
                                    loop_start.duration_since(at) >= Duration::from_millis(80)
                                });
                                if cooled {
                                    center_click_click_until = Some(
                                        loop_start + Duration::from_millis(hold_ms as u64),
                                    );
                                    self.backend.click(hold_ms as u32);
                                    center_click_last_at = Some(loop_start);
                                }
                            }

                            // ---- 位移（旧版 apply_move）----
                            let (move_x, move_y) = aim::compute_aim_move(
                                cfg,
                                mupp,
                                Some(&candidate),
                                crosshair.0,
                                crosshair.1,
                                movement_trigger,
                                last_recoil_down,
                                effective_fov_limit,
                                center_click_follow,
                                &mut recoil,
                                loop_start,
                            );
                            self.submit_move(move_x, move_y, key_strafe_dx, movement_was_down);
                        }
                        None => {
                            // 无目标：只保留后座补偿，否则按旧版语义取消/保持。
                            let (move_x, move_y) = aim::compute_aim_move(
                                cfg,
                                mupp,
                                None,
                                crosshair.0,
                                crosshair.1,
                                movement_trigger,
                                last_recoil_down,
                                effective_fov_limit,
                                center_click_follow,
                                &mut recoil,
                                loop_start,
                            );
                            self.submit_move(move_x, move_y, key_strafe_dx, movement_was_down);

                            if center_click_hold_down {
                                self.backend.set_left(false)?;
                                center_click_hold_down = false;
                            }
                        }
                    }
                }
                // 无新帧：保持上一帧命令（旧版语义——推理落后时补偿不中断）。
            } else {
                // 空闲（旧版 idle()）：后座补偿或取消；松开按住的中心左键。
                let (move_x, move_y) = aim::compute_aim_move(
                    cfg,
                    mupp,
                    None,
                    0.0,
                    0.0,
                    movement_trigger,
                    last_recoil_down,
                    effective_fov_limit,
                    false,
                    &mut recoil,
                    loop_start,
                );
                self.submit_move(move_x, move_y, key_strafe_dx, movement_was_down);

                if center_click_hold_down {
                    self.backend.set_left(false)?;
                    center_click_hold_down = false;
                }
                last_target_count = 0;
            }

            movement_was_down = movement_trigger;

            if let Some(error) = self.movement.take_failure() {
                self.join_threads();
                return Err(EngineError(format!("鼠标输出失败：{error}")));
            }

            frames_since_report += 1;

            // 节拍（旧版一致）：精确等待到帧截止；落后则快进截止点追赶。
            if cfg.fps_limit > 0.0 {
                wait_until_precise(next_frame_deadline);
                next_frame_deadline += frame_interval;
                while next_frame_deadline <= Instant::now() {
                    next_frame_deadline += frame_interval;
                }
            }

            // 1Hz 状态行（旧版 Qt 状态栏 ~33ms 刷新的终端等价物）。
            if loop_start.duration_since(last_report) >= Duration::from_secs(1) {
                let elapsed = report_window_start.elapsed().as_secs_f64().max(1e-6);
                let snapshot = EngineStatus {
                    fps: frames_since_report as f64 / elapsed,
                    capture_ms: self.capture_ms.load(Ordering::Relaxed) as f64 / 1000.0,
                    preprocess_ms: self.model.last_preprocess_ms,
                    run_ms: self.model.last_run_ms,
                    postprocess_ms: self.model.last_postprocess_ms,
                    move_x: self.movement.last_x() as f64,
                    move_y: self.movement.last_y() as f64,
                    targets: last_target_count,
                    crosshair_x: last_crosshair.0,
                    crosshair_y: last_crosshair.1,
                    recoil_y: last_recoil_down,
                    backend: self.backend.name().to_string(),
                    provider: self.model.provider_name.to_string(),
                    model_size: self.model.model_size,
                    gated: last_gated,
                };
                eprintln!(
                    "[status] fps={:.1} capture={:.2}ms pre/run/post={:.1}/{:.1}/{:.1}ms \
                     move=({},{}) targets={} crosshair=({:.0},{:.0}) recoil_y={:.2} \
                     backend={} ep={}",
                    snapshot.fps,
                    snapshot.capture_ms,
                    snapshot.preprocess_ms,
                    snapshot.run_ms,
                    snapshot.postprocess_ms,
                    snapshot.move_x,
                    snapshot.move_y,
                    snapshot.targets,
                    snapshot.crosshair_x,
                    snapshot.crosshair_y,
                    snapshot.recoil_y,
                    snapshot.backend,
                    snapshot.provider,
                );
                if let Some(shared) = &status {
                    *shared.lock().unwrap_or_else(|e| e.into_inner()) = snapshot;
                }
                last_report = loop_start;
                report_window_start = loop_start;
                frames_since_report = 0;
            }
        }

        // 正常退出：停抓屏线程、join 全部线程、释放按住的左键、传播抓屏错误。
        self.join_threads();
        if center_click_hold_down {
            let _ = self.backend.set_left(false);
        }
        if let Some(error) = self.take_capture_error() {
            return Err(EngineError(error));
        }
        Ok(())
    }

    /// 旧版 submit_move / submit_move_or_cancel 的语义：
    /// - 有位移 → submit（叠加 key_strafe 水平补偿）；
    /// - 无位移且上一帧在移动 → strafe ≠ 0 则只发 strafe，否则 cancel；
    /// - 无位移且上一帧也没动 → 什么都不做（避免冗余 cancel）。
    fn submit_move(&self, move_x: f64, move_y: f64, strafe: f64, movement_was_down: bool) {
        if move_x != 0.0 || move_y != 0.0 {
            self.movement.submit(move_x + strafe, move_y);
        } else if movement_was_down {
            if strafe != 0.0 {
                self.movement.submit(strafe, 0.0);
            } else {
                self.movement.cancel();
            }
        }
    }

    fn take_capture_error(&self) -> Option<String> {
        self.capture_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    fn join_threads(&mut self) {
        self.stop_capture.store(true, Ordering::Relaxed);
        if let Some(handle) = self.capture_thread.take() {
            let _ = handle.join();
        }
        self.movement.stop();
    }
}
