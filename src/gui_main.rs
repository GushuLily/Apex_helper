//! 图形控制台（egui/eframe）。
//!
//! 一个窗口完成全部操作：参数表单（滑条/输入框）、模型文件选择（换模型）、
//! 实时状态、启动/停止。配置约定与 CLI 一致：读写 exe 同目录的
//! `_config.json`；相对 MODEL_PATH 按配置文件所在目录解析。
//!
//! 「应用并重启」= 保存当前参数到 _config.json 并重建引擎（含重新加载模型）。
//! 引擎在后台线程运行，主循环每秒把状态快照写入共享的 `EngineStatus`，
//! 本窗口以 2Hz 读取显示。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use thread_aim_rs::config::Config;
use thread_aim_rs::engine::{Engine, EngineError, EngineStatus};
use thread_aim_rs::{inference, output};
use eframe::egui;

// ---------------------------------------------------------------- 工具

/// 表单行：标签 + DragValue（数值参数的主编辑方式：可拖、可输入、有范围）。
macro_rules! row_num {
    ($ui:expr, $label:expr, $value:expr, $range:expr) => {
        $ui.label($label);
        $ui.add(egui::DragValue::new($value).range($range));
    };
    ($ui:expr, $label:expr, $value:expr, $range:expr, speed $speed:expr) => {
        $ui.label($label);
        $ui.add(egui::DragValue::new($value).range($range).speed($speed));
    };
}

/// 表单行：标签 + 单行文本。
macro_rules! row_text {
    ($ui:expr, $label:expr, $value:expr) => {
        $ui.label($label);
        $ui.add(
            egui::TextEdit::singleline($value)
                .desired_width(f32::INFINITY)
                .hint_text($label),
        );
    };
}

/// 表单行：标签 + 下拉框。
macro_rules! row_combo {
    ($ui:expr, $id:expr, $label:expr, $value:expr, $options:expr) => {
        $ui.label($label);
        {
            let current = $value.as_str();
            egui::ComboBox::from_id_salt($id)
                .selected_text(current)
                .show_ui($ui, |ui| {
                    for option in $options {
                        ui.selectable_value($value, option.to_string(), option);
                    }
                });
        }
    };
}

fn grab_label(v: f64) -> String {
    format!("×{v}")
}

/// 选中文件若位于 base 之下 → 返回相对路径（便于配置随目录整体搬动），
/// 否则返回绝对路径。
fn relative_or_absolute(path: &Path, base: &Path) -> String {
    match path.strip_prefix(base) {
        Ok(rel) if !rel.as_os_str().is_empty() => {
            rel.to_string_lossy().replace('\\', "/")
        }
        _ => path.to_string_lossy().to_string(),
    }
}

// ---------------------------------------------------------------- 引擎线程

struct RunningEngine {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Result<(), EngineError>>>,
}

// ---------------------------------------------------------------- 应用

struct AimApp {
    cfg: Config,
    config_path: PathBuf,
    /// ORT 环境：一个进程只允许一个 Environment，首次启动时创建。
    env: Option<ort::environment::Environment>,
    running: Option<RunningEngine>,
    status: Arc<Mutex<EngineStatus>>,
    last_status_poll: Instant,
    last_error: Option<String>,
    notice: Option<String>,
}

impl AimApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|path| path.parent().map(|parent| parent.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let config_path = exe_dir.join("_config.json");
        let (cfg, error) = match Config::load(&config_path) {
            Ok(cfg) => (cfg, None),
            Err(error) => (
                Config::default(),
                Some(format!("配置加载失败（使用内建默认值）：{error}")),
            ),
        };
        let mut app = Self {
            cfg,
            config_path,
            env: None,
            running: None,
            status: Arc::new(Mutex::new(EngineStatus::default())),
            last_status_poll: Instant::now(),
            last_error: error,
            notice: None,
        };
        // 自动化/测试钩子：THREAD_AIM_AUTOSTART=1 → 启动即开始引擎
        //（无人值守验证 start_engine 全路径用；日常双击不受影响）。
        if std::env::var_os("THREAD_AIM_AUTOSTART").is_some() {
            app.start_engine();
        }
        app
    }

    fn config_dir(&self) -> PathBuf {
        self.config_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    fn is_running(&self) -> bool {
        self.running.is_some()
    }

    fn stop_engine(&mut self) {
        if let Some(mut running) = self.running.take() {
            running.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = running.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// 引擎线程若已结束（出错/异常）收集结果并显示。
    fn poll_engine(&mut self) {
        let finished = self
            .running
            .as_ref()
            .and_then(|running| running.handle.as_ref())
            .is_some_and(|handle| handle.is_finished());
        if !finished {
            return;
        }
        let mut running = self.running.take().expect("上面已检查");
        if let Some(handle) = running.handle.take() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => self.last_error = Some(format!("引擎已退出：{error}")),
                Err(_) => self.last_error = Some("引擎线程 panic".to_string()),
            }
        }
    }

    fn start_engine(&mut self) {
        // 1. 模型路径（相对路径按配置目录解析，须存在）。
        let model_path = {
            let path = Path::new(&self.cfg.model_path);
            if path.is_absolute() {
                path.to_path_buf()
            } else {
                self.config_dir().join(path)
            }
        };
        if !model_path.is_file() {
            self.last_error =
                Some(format!("模型文件不存在: {}（可点「浏览…」选择）", model_path.display()));
            return;
        }

        // 2. ORT 环境（进程内仅创建一次）。
        if self.env.is_none() {
            match ort::init().build() {
                Ok(env) => self.env = Some(env),
                Err(error) => {
                    self.last_error = Some(format!("ORT 环境初始化失败：{error}"));
                    return;
                }
            }
        }

        // 3. 模型（换模型 = 用新路径重新加载会话）。
        let env = self.env.as_ref().expect("上面已创建");
        let model = match inference::Model::load(env, &self.cfg, &model_path) {
            Ok(model) => model,
            Err(error) => {
                self.last_error = Some(format!("模型加载失败：{error}"));
                return;
            }
        };
        let start_info = format!(
            "已启动：model_size={} EP={} backend={}",
            model.model_size, model.provider_name, self.cfg.output_backend
        );

        // 4. 输出后端。
        let backend = match output::make_backend(&self.cfg) {
            Ok(backend) => backend,
            Err(error) => {
                self.last_error = Some(format!("输出后端创建失败：{error}"));
                return;
            }
        };

        // 5. 引擎 + 后台线程（主循环在子线程跑，stop 标志停止）。
        let mut engine = match Engine::new(&self.cfg, model, backend) {
            Ok(engine) => engine,
            Err(error) => {
                self.last_error = Some(format!("引擎初始化失败：{error}"));
                return;
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_for_thread = Arc::clone(&stop);
        let status = Arc::clone(&self.status);
        let handle =
            std::thread::spawn(move || engine.run(stop_for_thread, None, Some(status)));
        self.running = Some(RunningEngine {
            stop,
            handle: Some(handle),
        });
        self.last_error = None;
        self.notice = Some(start_info);
    }

    fn save_config(&mut self) -> bool {
        self.cfg.normalize();
        match self.cfg.save(&self.config_path) {
            Ok(()) => {
                self.notice = Some(format!("已保存：{}", self.config_path.display()));
                true
            }
            Err(error) => {
                self.last_error = Some(format!("写配置失败：{error}"));
                false
            }
        }
    }

    fn apply_and_restart(&mut self) {
        if !self.save_config() {
            return;
        }
        let was_running = self.is_running();
        self.stop_engine();
        if was_running {
            self.start_engine();
        }
    }

    fn pick_model(&mut self) {
        let directory = self.config_dir();
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("ONNX 模型", &["onnx"])
            .set_directory(&directory)
            .pick_file()
        {
            self.cfg.model_path = relative_or_absolute(&path, &directory);
            self.notice = Some(format!("已选择模型：{}", path.display()));
        }
    }

    /// 顶部状态栏文本。
    fn status_text(&self, status: &EngineStatus) -> String {
        if !self.is_running() {
            return "已停止".to_string();
        }
        let inference_ms = status.preprocess_ms + status.run_ms + status.postprocess_ms;
        format!(
            "运行中 · fps={:.0} · 抓屏={:.2}ms · 推理={:.1}ms · 目标={} · 模型={} · {} · {} · 门控：{}",
            status.fps,
            status.capture_ms,
            inference_ms,
            status.targets,
            status.model_size,
            status.provider,
            status.backend,
            if status.gated { "游戏内" } else { "等待游戏（前台+光标隐藏）" },
        )
    }
}

// ---------------------------------------------------------------- UI

impl eframe::App for AimApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_engine();
        // 引擎 1Hz 写状态；本窗口 2Hz 重绘读取即可（也保证有事件时刷新）。
        if self.last_status_poll.elapsed() >= Duration::from_millis(500) {
            self.last_status_poll = Instant::now();
            ui.ctx().request_repaint();
        }
        let status = self
            .status
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone();

        // ---- 顶栏：启动/停止 + 状态 ----
        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.is_running() {
                    if ui
                        .add_sized([88.0, 26.0], egui::Button::new("停止"))
                        .on_hover_text("停止引擎（参数修改需「应用并重启」）")
                        .clicked()
                    {
                        self.stop_engine();
                        self.notice = Some("已停止".to_string());
                    }
                } else if ui
                    .add_sized([88.0, 26.0], egui::Button::new("启动"))
                    .clicked()
                {
                    self.start_engine();
                }
                ui.separator();
                ui.label(self.status_text(&status));
            });
        });

        // ---- 错误/通知栏 ----
        if let Some(error) = self.last_error.clone() {
            egui::Panel::bottom("error_bar").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(egui::Color32::from_rgb(240, 128, 128), format!("⚠ {error}"));
                    if ui.small_button("清除").clicked() {
                        self.last_error = None;
                    }
                });
            });
        } else if let Some(notice) = self.notice.clone() {
            egui::Panel::bottom("notice_bar").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(egui::Color32::from_rgb(140, 200, 140), notice);
                    if ui.small_button("清除").clicked() {
                        self.notice = None;
                    }
                });
            });
        }

        // ---- 左栏：模型、输出、全局操作 ----
        egui::Panel::left("left_panel")
            .resizable(true)
            .default_size(370.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .add_sized([120.0, 30.0], egui::Button::new("应用并重启"))
                            .on_hover_text("保存参数到 _config.json；引擎在运行则用新参数重启（含重新加载模型）")
                            .clicked()
                        {
                            self.apply_and_restart();
                        }
                        if ui.add_sized([90.0, 30.0], egui::Button::new("保存配置")).clicked() {
                            self.save_config();
                        }
                    });
                    ui.separator();

                    egui::CollapsingHeader::new("模型与推理")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.label("MODEL_PATH（相对配置目录或绝对路径）：");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.cfg.model_path)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("例如 Apex.onnx"),
                            );
                            if ui.button("浏览…（选择 .onnx 换模型）").clicked() {
                                self.pick_model();
                            }
                            ui.add_space(4.0);
                            egui::Grid::new("model_grid")
                                .num_columns(2)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    row_combo!(
                                        ui,
                                        "execution_provider",
                                        "EXECUTION_PROVIDER",
                                        &mut self.cfg.execution_provider,
                                        ["auto", "directml", "cpu"]
                                    );
                                    ui.end_row();
                                    row_text!(ui, "MODEL_TYPE", &mut self.cfg.model_type);
                                    ui.end_row();
                                    ui.checkbox(
                                        &mut self.cfg.input_255,
                                        "INPUT_255（输入 0..255）",
                                    );
                                    ui.end_row();
                                    row_num!(
                                        ui,
                                        "DML_DEVICE_ID",
                                        &mut self.cfg.dml_device_id,
                                        0..=16u32
                                    );
                                    ui.end_row();
                                    row_num!(
                                        ui,
                                        "OUTPUT_INDEX（显示器）",
                                        &mut self.cfg.output_index,
                                        0..=16u32
                                    );
                                    ui.end_row();
                                });
                            ui.label(
                                "提示：EXECUTION_PROVIDER=auto 时优先 DirectML，\n不可用则回退 CPU 并警告。",
                            );
                        });

                    egui::CollapsingHeader::new("输出后端")
                        .default_open(true)
                        .show(ui, |ui| {
                            egui::Grid::new("output_grid")
                                .num_columns(2)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    row_combo!(
                                        ui,
                                        "output_backend",
                                        "OUTPUT_BACKEND",
                                        &mut self.cfg.output_backend,
                                        ["sendinput", "kmnet", "hybrid"]
                                    );
                                    ui.end_row();
                                    row_text!(ui, "KMNET_IP", &mut self.cfg.kmnet_ip);
                                    ui.end_row();
                                    row_text!(ui, "KMNET_PORT", &mut self.cfg.kmnet_port);
                                    ui.end_row();
                                    row_text!(ui, "KMNET_MAC", &mut self.cfg.kmnet_mac);
                                    ui.end_row();
                                    ui.checkbox(
                                        &mut self.cfg.kmnet_encrypted,
                                        "KMNET_ENCRYPTED（XXTEA 加密包）",
                                    );
                                    ui.end_row();
                                    row_num!(
                                        ui,
                                        "KMNET_MONITOR_PORT（0=随机）",
                                        &mut self.cfg.kmnet_monitor_port,
                                        0..=65535u32
                                    );
                                    ui.end_row();
                                });
                            ui.label(
                                "注意：kmnet/hybrid 启动时与 kmBox 握手（1 秒超时），\nkmBox 未开机或 IP/MAC 不对会报错。\nsendinput 始终可用（本机鼠标事件）。",
                            );
                        });
                });
            });

        // ---- 中栏：参数分组 ----
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.label(
                    "参数即 _config.json 的字段（拖条可拖、可键盘输入）。改完点左侧「应用并重启」。\n\
                     真正动鼠标需要：游戏窗口在前台且标题含关键字 + 光标隐藏 + 按住触发键。",
                );
                ui.add_space(6.0);

                // ---- 屏幕与频率 ----
                ui.group(|ui| {
                    ui.heading("屏幕与频率");
                    egui::Grid::new("screen_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            row_num!(ui, "SCREEN_X", &mut self.cfg.screen_x, 720..=7680i32);
                            ui.end_row();
                            row_num!(ui, "SCREEN_Y", &mut self.cfg.screen_y, 400..=4320i32);
                            ui.end_row();
                            row_num!(
                                ui,
                                "FPS_LIMIT（0=不限）",
                                &mut self.cfg.fps_limit,
                                0.0..=360.0,
                                speed 1.0
                            );
                            ui.end_row();
                            ui.label("GRAB_SIZE_SCALE");
                            {
                                let current = grab_label(self.cfg.grab_size_scale);
                                egui::ComboBox::from_id_salt("grab_size_scale")
                                    .selected_text(&current)
                                    .show_ui(ui, |ui| {
                                        for value in [0.75f64, 1.0, 1.5, 2.0] {
                                            ui.selectable_value(
                                                &mut self.cfg.grab_size_scale,
                                                value,
                                                grab_label(value),
                                            );
                                        }
                                    });
                            }
                            ui.end_row();
                            row_num!(
                                ui,
                                "Y_MOVEMENT_SCALE",
                                &mut self.cfg.y_movement_scale,
                                0.1..=4.0,
                                speed 0.05
                            );
                            ui.end_row();
                        });
                });

                // ---- 检测与目标 ----
                ui.group(|ui| {
                    ui.heading("检测与目标");
                    egui::Grid::new("detect_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            row_num!(ui, "TARGET（类别 id）", &mut self.cfg.target, 0..=80i32);
                            ui.end_row();
                            row_num!(
                                ui,
                                "CONF_T（置信度阈值）",
                                &mut self.cfg.conf_t,
                                0.01..=0.95,
                                speed 0.01
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "IOU_T（NMS 阈值）",
                                &mut self.cfg.iou_t,
                                0.05..=0.95,
                                speed 0.01
                            );
                            ui.end_row();
                            row_num!(ui, "POST_X（框内瞄准点）", &mut self.cfg.post_x, 0.0..=1.0, speed 0.01);
                            ui.end_row();
                            row_num!(ui, "POST_Y（框内瞄准点）", &mut self.cfg.post_y, 0.0..=1.0, speed 0.01);
                            ui.end_row();
                            row_combo!(
                                ui,
                                "target_select",
                                "TARGET_SELECT",
                                &mut self.cfg.target_select,
                                ["nearest", "largest"]
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "FOV_LIMIT（0=不限）",
                                &mut self.cfg.fov_limit,
                                0.0..=2000.0,
                                speed 5.0
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "FOV_LIMIT_ADS（0=沿用）",
                                &mut self.cfg.fov_limit_ads,
                                0.0..=2000.0,
                                speed 5.0
                            );
                            ui.end_row();
                        });
                });

                // ---- 瞄准手感 ----
                ui.group(|ui| {
                    ui.heading("瞄准手感");
                    egui::Grid::new("aim_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            row_num!(ui, "GAME_FOV", &mut self.cfg.game_fov, 60.0..=150.0, speed 0.5);
                            ui.end_row();
                            row_num!(
                                ui,
                                "GAME_SENSITIVITY",
                                &mut self.cfg.game_sensitivity,
                                0.1..=10.0,
                                speed 0.05
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "AIM_MAX_MOVE（每帧上限 a）",
                                &mut self.cfg.aim_max_move,
                                1.0..=100.0,
                                speed 0.5
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "AIM_CURVE_C（曲线常数 c）",
                                &mut self.cfg.aim_curve_c,
                                1.0..=500.0,
                                speed 1.0
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CENTER_CLICK_AIM_MAX_MOVE（0=沿用）",
                                &mut self.cfg.center_click_aim_max_move,
                                0.0..=50.0,
                                speed 0.25
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "MIN_MOVE_PX（最小步长）",
                                &mut self.cfg.min_move_px,
                                0.1..=20.0,
                                speed 0.1
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CENTER_CLICK_HOLD_MS",
                                &mut self.cfg.center_click_hold_ms,
                                0..=500i32
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CENTER_CLICK_WIDTH_PERCENT",
                                &mut self.cfg.center_click_width_percent,
                                10..=100i32
                            );
                            ui.end_row();
                            ui.checkbox(
                                &mut self.cfg.center_click_aim_enabled,
                                "CENTER_CLICK_AIM_ENABLED（中心左键跟随）",
                            );
                            ui.end_row();
                        });
                });

                // ---- 后座与横移 ----
                ui.group(|ui| {
                    ui.heading("后座与横移");
                    egui::Grid::new("recoil_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            row_num!(
                                ui,
                                "RECOIL_MANUAL_RATE（次/秒）",
                                &mut self.cfg.recoil_manual_rate,
                                1.0..=100.0,
                                speed 0.5
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "RECOIL_MANUAL_DOWN",
                                &mut self.cfg.recoil_manual_down,
                                0.01..=2.0,
                                speed 0.01
                            );
                            ui.end_row();
                            ui.checkbox(&mut self.cfg.recoil_spin_enabled, "RECOIL_SPIN_ENABLED（旋转压枪）");
                            ui.end_row();
                            row_num!(
                                ui,
                                "RECOIL_SPIN_RADIUS_PX",
                                &mut self.cfg.recoil_spin_radius_px,
                                0.1..=20.0,
                                speed 0.1
                            );
                            ui.end_row();
                            ui.checkbox(
                                &mut self.cfg.recoil_spin_counterclockwise,
                                "RECOIL_SPIN_COUNTERCLOCKWISE（逆时针）",
                            );
                            ui.end_row();
                            ui.checkbox(
                                &mut self.cfg.key_strafe_mouse_enabled,
                                "KEY_STRAFE_MOUSE_ENABLED（A/D 横移补偿）",
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "KEY_STRAFE_MOUSE_MOVE_PX",
                                &mut self.cfg.key_strafe_mouse_move_px,
                                1.0..=30.0,
                                speed 0.5
                            );
                            ui.end_row();
                        });
                });

                // ---- 触发键与窗口 ----
                ui.group(|ui| {
                    ui.heading("触发键与窗口");
                    egui::Grid::new("trigger_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            row_combo!(
                                ui,
                                "trigger_button",
                                "TRIGGER_BUTTON（主触发）",
                                &mut self.cfg.trigger_button,
                                ["left", "right", "side1", "side2", "none"]
                            );
                            ui.end_row();
                            row_combo!(
                                ui,
                                "trigger_button1",
                                "TRIGGER_BUTTON1（中心左键）",
                                &mut self.cfg.trigger_button1,
                                ["side2", "side1", "left", "right", "none"]
                            );
                            ui.end_row();
                            row_text!(
                                ui,
                                "FOREGROUND_WINDOW_KEYWORD",
                                &mut self.cfg.foreground_window_keyword
                            );
                            ui.end_row();
                        });
                });

                // ---- 准星找色 ----
                ui.group(|ui| {
                    ui.heading("准星找色");
                    egui::Grid::new("crosshair_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            ui.checkbox(
                                &mut self.cfg.crosshair_color_enabled,
                                "CROSSHAIR_COLOR_ENABLED（用找色代替屏幕中心）",
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CROSSHAIR_COLOR_R",
                                &mut self.cfg.crosshair_color_r,
                                0..=255i32
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CROSSHAIR_COLOR_G",
                                &mut self.cfg.crosshair_color_g,
                                0..=255i32
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CROSSHAIR_COLOR_B",
                                &mut self.cfg.crosshair_color_b,
                                0..=255i32
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CROSSHAIR_COLOR_TOLERANCE",
                                &mut self.cfg.crosshair_color_tolerance,
                                0..=255i32
                            );
                            ui.end_row();
                            row_num!(
                                ui,
                                "CROSSHAIR_SEARCH_RADIUS",
                                &mut self.cfg.crosshair_search_radius,
                                10..=500i32
                            );
                            ui.end_row();
                        });
                });
            });
        });
    }
}

// ---------------------------------------------------------------- 入口

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1060.0, 720.0])
            .with_min_inner_size([880.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "thread_aim 控制台",
        options,
        Box::new(|cc| Ok(Box::new(AimApp::new(cc)))),
    )
}
