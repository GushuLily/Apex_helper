//! 单线程引擎：抓屏 → 推理 → 吸附 → 鼠标位移；身法按键同循环更新。
//!
//! 门控：前台窗口关键字匹配 + 触发键按住时才输出瞄准位移。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowTextW};

use crate::aim;
use crate::capture::Capture;
use crate::config::Config;
use crate::hook::PressLogArc;
use crate::inference::Model;
use crate::output::Backend;
use crate::strafe::{self, DirMap};

/// UI 轮询的状态快照。
#[derive(Default)]
pub struct Status {
    pub fps: f64,
    pub infer_ms: f64,
    pub targets: usize,
    pub backend: String,
    pub error: Option<String>,
}

/// 前台窗口标题是否包含关键字（不区分大小写）。
fn foreground_ok(keyword: &str) -> bool {
    if keyword.is_empty() {
        return true;
    }
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_invalid() {
            return false;
        }
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, &mut buf);
        if len <= 0 {
            return false;
        }
        let title = String::from_utf16_lossy(&buf[..len as usize]);
        title.to_lowercase().contains(&keyword.to_lowercase())
    }
}

#[allow(clippy::type_complexity)]
pub fn run(
    cfg: Arc<Mutex<Config>>,
    backend: Arc<dyn Backend>,
    mut model: Model,
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<Status>>,
    press: PressLogArc,
    dir_map: DirMap,
) {
    let grab_size = {
        let cfgc = cfg.lock().unwrap();
        cfgc.grab_size(model.model_size as i32)
    };
    let coordinate_scale = grab_size as f64 / model.model_size as f64;
    let mut capture = Capture::new(&cfg.lock().unwrap(), grab_size as u32).expect("抓屏初始化");
    let mut frame_buf = vec![0u8; grab_size as usize * grab_size as usize * 4];
    let mut input_buf: Vec<f32> = Vec::new();
    let mut strafe_state = strafe::State::default();
    let mut last = Instant::now();
    let mut fps_ema = 0.0f64;

    while !stop.load(Ordering::Relaxed) {
        let now = Instant::now();
        let tick = {
            let cfgc = cfg.lock().unwrap();
            if cfgc.fps_limit > 0.0 {
                (1.0 / cfgc.fps_limit).max(0.001)
            } else {
                0.004
            }
        };

        let cfgc = cfg.lock().unwrap().clone();
        let gate = foreground_ok(&cfgc.foreground_window_keyword);
        let aim_trigger = gate && backend.button_down(&cfgc.trigger_button);
        let follow_trigger = gate && backend.button_down(&cfgc.trigger_button1);

        let mut targets = 0usize;
        if aim_trigger || follow_trigger {
            if capture.capture_into(&mut frame_buf).unwrap_or(false) {
                match model.infer(&frame_buf, grab_size as u32, &mut input_buf) {
                    Ok(detections) => {
                        let mupp = aim::apex_mouse_units_per_screen_pixel(
                            cfgc.game_sensitivity,
                            cfgc.game_fov,
                            cfgc.screen_x,
                            cfgc.screen_y,
                        );
                        let candidates = aim::build_candidates(
                            &detections,
                            cfgc.target,
                            coordinate_scale,
                            cfgc.post_x,
                            cfgc.post_y,
                        );
                        let center = grab_size as f64 / 2.0;
                        let band = grab_size as f64
                            * cfgc.center_follow_width_percent as f64
                            / 100.0;
                        let target = aim::select_target(&candidates, center, center, false);
                        let candidate = target.and_then(|index| candidates.get(index));
                        let active = match (aim_trigger, follow_trigger, candidate) {
                            (true, _, Some(_)) => true,
                            (_, true, Some(c)) => {
                                (c.center_x - center).abs() <= band / 2.0
                                    && (c.center_y - center).abs() <= band / 2.0
                            }
                            _ => false,
                        };
                        let ads = backend.button_down("right");
                        let fov = if ads && cfgc.fov_limit_ads > 0.0 {
                            cfgc.fov_limit_ads
                        } else {
                            cfgc.fov_limit
                        };
                        let (dx, dy) = aim::compute_aim_move(
                            &cfgc,
                            mupp,
                            candidate.filter(|_| active),
                            center,
                            center,
                            true,
                            fov,
                        );
                        targets = candidates.len();
                        if dx != 0.0 || dy != 0.0 {
                            let _ = backend.move_delta(dx.round() as i32, dy.round() as i32);
                        }
                        {
                            let mut st = status.lock().unwrap();
                            st.infer_ms = model.last_run_ms;
                        }
                    }
                    Err(error) => {
                        let mut st = status.lock().unwrap();
                        st.error = Some(error.0);
                    }
                }
            }
        }

        // 身法：物理按键 + SOCD + 连发相位 → 差分发键。
        let press_guard = press.lock().unwrap();
        let cfg_guard = cfg.lock().unwrap();
        strafe::update(
            &mut strafe_state,
            &press_guard,
            &cfg_guard,
            &dir_map,
            &|vk, down| {
                let _ = backend.set_key(vk, down);
            },
            now,
        );
        drop(cfg_guard);
        drop(press_guard);

        // 状态与限速。
        let elapsed = last.elapsed().as_secs_f64();
        last = Instant::now();
        if elapsed > 0.0 {
            fps_ema = if fps_ema == 0.0 {
                1.0 / elapsed
            } else {
                fps_ema * 0.9 + (1.0 / elapsed) * 0.1
            };
        }
        {
            let mut st = status.lock().unwrap();
            st.fps = fps_ema;
            st.targets = targets;
            st.backend = backend.name().to_string();
        }
        let sleep = Duration::from_secs_f64(tick).saturating_sub(last.elapsed());
        if !sleep.is_zero() {
            std::thread::sleep(sleep);
        }
    }

    strafe::release_all(&mut strafe_state, &|vk, down| {
        let _ = backend.set_key(vk, down);
    });
}
