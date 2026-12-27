//! thread_aim 单程序入口：一个 egui 窗口完成参数调试与引擎启停。
//!
//! 顶栏 = 启动/停止 + 状态 + 保存/应用并重启；主体 = 单列可滚动参数分区
//! （瞄准 / 身法 / 系统）。参数即时写入共享配置（引擎每 tick 读取），
//! 模型与后端在「启动」时重建。最小化隐藏至托盘（托盘图标右键可恢复/退出）。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

use thread_aim_rs::config::Config;
use thread_aim_rs::engine::{self, Status};
use thread_aim_rs::hook;
use thread_aim_rs::inference::Model;
use thread_aim_rs::output;
use thread_aim_rs::strafe;

// ---------------------------------------------------------------- 托盘

/// 系统托盘 + 最小化隐藏。窗口标题须与 `main()` 中一致（按标题找 HWND）。
/// 所有状态与调用都只发生在 UI 线程（窗口过程由同一线程的消息循环派发）。
mod tray {
    use std::mem::{size_of, transmute};
    use std::ptr::{addr_of, addr_of_mut};

    use eframe::egui;
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NOTIFYICONDATAW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CallWindowProcW, CreatePopupMenu, DestroyMenu, FindWindowW, GetCursorPos,
        GetWindowLongPtrW, GWLP_WNDPROC, HICON, IDI_APPLICATION, IsIconic, IsWindow, LoadIconW,
        IsWindowVisible, MF_STRING, SetForegroundWindow, SetWindowLongPtrW, ShowWindow, SW_HIDE,
        SW_RESTORE, SW_SHOW, TrackPopupMenu, TPM_RIGHTBUTTON, WNDPROC, WM_APP, WM_COMMAND,
        WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_RBUTTONUP,
    };
    use windows::core::w;
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

    const TRAY_ID: u32 = 1;
    /// Shell_NotifyIconW 回调消息：右键/左键事件经消息循环派发到本窗口过程。
    const TRAY_CALLBACK: u32 = WM_APP + 1;
    /// 窗口尺寸消息：lparam 低 16 位为 0 = 刚被最小化。
    const WM_SIZE: u32 = 0x0005;
    const IDM_SHOW: usize = 101;
    const IDM_QUIT: usize = 102;

    struct State {
        hwnd: HWND,
        orig_proc: WNDPROC,
        hidden: bool,
        icon_added: bool,
        ctx: Option<egui::Context>,
    }

    // 单线程（UI 线程）访问，static mut 足够。
    static mut STATE: Option<State> = None;
    static mut CTX: Option<egui::Context> = None;

    /// 托盘图标数据：精简布局（与 PowerShell 验证成功的结构一致）。
    /// 部分 shell 版本对完整 NOTIFYICONDATAW 的 cbSize/union 布局挑剔，
    /// 完整 976 字节结构实测 NIM_ADD 返回 FALSE。
    #[repr(C)]
    struct TrayIconData {
        cb_size: u32,
        hwnd: HWND,
        uid: u32,
        uflags: u32,
        callback: u32,
        icon: HICON,
        tip: [u16; 128],
    }

    unsafe fn icon_data(hwnd: HWND) -> TrayIconData {
        let mut tip = [0u16; 128];
        for (index, unit) in "thread_aim 控制台".encode_utf16().take(127).enumerate() {
            tip[index] = unit;
        }
        TrayIconData {
            cb_size: size_of::<TrayIconData>() as u32,
            hwnd,
            uid: TRAY_ID,
            uflags: NIF_MESSAGE.0 | NIF_ICON.0 | NIF_TIP.0,
            callback: TRAY_CALLBACK,
            icon: LoadIconW(None, IDI_APPLICATION).unwrap_or_default(),
            tip,
        }
    }

    unsafe fn add_icon(hwnd: HWND) -> bool {
        // 尽力初始化 COM（与验证成功的调用环境一致）；已初始化时返回 S_FALSE，忽略。
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let data = icon_data(hwnd);
        let ok = Shell_NotifyIconW(
            NIM_ADD,
            (&data as *const TrayIconData).cast::<NOTIFYICONDATAW>(),
        )
        .as_bool();
        ok
    }

    /// 初始化：按标题找窗口、子类化窗口过程、添加托盘图标。
    /// 窗口尚未创建时静默跳过，`poll_minimize` 会重试。
    pub fn init(ctx: &egui::Context) {
        unsafe {
            CTX = Some(ctx.clone());
            try_install();
        }
    }

    unsafe fn try_install() {
        if (&*addr_of!(STATE)).is_some() {
            return;
        }
        let Ok(hwnd) = FindWindowW(None, w!("thread_aim 控制台")) else {
            return;
        };
        let orig_proc: WNDPROC = transmute(GetWindowLongPtrW(hwnd, GWLP_WNDPROC));
        let proc: WNDPROC = Some(wnd_proc);
        SetWindowLongPtrW(hwnd, GWLP_WNDPROC, transmute(proc));

        let added = add_icon(hwnd);
        STATE = Some(State {
            hwnd,
            orig_proc,
            hidden: false,
            icon_added: added,
            ctx: (&*addr_of!(CTX)).clone(),
        });
    }

    /// 图标添加失败时的重试（例如首帧时窗口尚未完全就绪）。
    unsafe fn retry_add_icon(state: &mut State) {
        if add_icon(state.hwnd) {
            state.icon_added = true;
        }
    }

    unsafe fn restore(state: &mut State) {
        let _ = ShowWindow(state.hwnd, SW_RESTORE);
        if !IsWindowVisible(state.hwnd).as_bool() {
            let _ = ShowWindow(state.hwnd, SW_SHOW);
            if IsIconic(state.hwnd).as_bool() {
                let _ = ShowWindow(state.hwnd, SW_RESTORE);
            }
        }
        let _ = SetForegroundWindow(state.hwnd);
        if let Some(ctx) = state.ctx.clone() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        state.hidden = false;
    }

    unsafe fn show_menu(hwnd: HWND) {
        let Ok(menu) = CreatePopupMenu() else {
            return;
        };
        let _ = AppendMenuW(menu, MF_STRING, IDM_SHOW, w!("显示主窗口"));
        let _ = AppendMenuW(menu, MF_STRING, IDM_QUIT, w!("退出"));
        let mut point = POINT::default();
        let _ = GetCursorPos(&mut point);
        // 菜单消失需要窗口先激活（经典托盘菜单做法）。
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(menu, TPM_RIGHTBUTTON, point.x, point.y, None, hwnd, None);
        let _ = DestroyMenu(menu);
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let Some(state) = (&mut *addr_of_mut!(STATE)).as_mut() else {
            return CallWindowProcW(None, hwnd, msg, wparam, lparam);
        };
        match msg {
            TRAY_CALLBACK => {
                match lparam.0 as u32 {
                    WM_LBUTTONUP | WM_LBUTTONDBLCLK => restore(state),
                    WM_RBUTTONUP => show_menu(state.hwnd),
                    _ => {}
                }
                LRESULT(0)
            }
            WM_COMMAND => {
                match (wparam.0 as u32 & 0xFFFF) as usize {
                    IDM_SHOW => restore(state),
                    IDM_QUIT => {
                        if let Some(ctx) = state.ctx.clone() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    }
                    _ => {}
                }
                LRESULT(0)
            }
            WM_SIZE => {
                // 最小化 → 隐藏至托盘（任务栏按钮消失，靠托盘图标/右键菜单复原）。
                if (lparam.0 as u32 & 0xFFFF) == 0 && !state.hidden {
                    let _ = ShowWindow(state.hwnd, SW_HIDE);
                    state.hidden = true;
                }
                CallWindowProcW(state.orig_proc, hwnd, msg, wparam, lparam)
            }
            _ => CallWindowProcW(state.orig_proc, hwnd, msg, wparam, lparam),
        }
    }

    /// 每帧调用：句柄失效重装、图标补挂；最小化兜底隐藏。
    pub fn poll_minimize() {
        unsafe {
            if let Some(state) = (&*addr_of!(STATE)).as_ref() {
                if !IsWindow(Some(state.hwnd)).as_bool() {
                    let _ = (&mut *addr_of_mut!(STATE)).take();
                }
            }
            if (&*addr_of!(STATE)).is_none() {
                try_install();
            }
            let Some(state) = (&mut *addr_of_mut!(STATE)).as_mut() else {
                return;
            };
            if !state.icon_added {
                retry_add_icon(state);
            }
            if !state.hidden && IsIconic(state.hwnd).as_bool() {
                let _ = ShowWindow(state.hwnd, SW_HIDE);
                state.hidden = true;
            }
        }
    }

    /// 退出时移除托盘图标。
    pub fn remove() {
        unsafe {
            if let Some(state) = (&mut *addr_of_mut!(STATE)).take() {
                if state.icon_added {
                    let data = TrayIconData {
                        uflags: 0,
                        ..icon_data(state.hwnd)
                    };
                    let _ = Shell_NotifyIconW(
                        NIM_DELETE,
                        (&data as *const TrayIconData).cast::<NOTIFYICONDATAW>(),
                    );
                }
            }
            CTX = None;
        }
    }
}

// ---------------------------------------------------------------- 应用

struct Running {
    stop: Arc<AtomicBool>,
    handle: std::thread::JoinHandle<()>,
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|parent| parent.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// 相对路径按 exe 目录解析；绝对路径原样返回。
fn resolve(base: &Path, text: &str) -> PathBuf {
    let path = Path::new(text);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

struct App {
    cfg: Arc<Mutex<Config>>,
    config_path: PathBuf,
    /// ORT 环境：一个进程只允许一个 Environment，首次启动时创建。
    env: Option<ort::environment::Environment>,
    running: Option<Running>,
    status: Option<Arc<Mutex<Status>>>,
    last_repaint: Instant,
    error: Option<String>,
    notice: Option<String>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let config_path = exe_dir().join("_config.json");
        let (cfg, error) = match Config::load(&config_path) {
            Ok(cfg) => (cfg, None),
            Err(error) => (
                Config::default(),
                Some(format!("配置加载失败（使用内建默认值）：{error}")),
            ),
        };
        tray::init(&cc.egui_ctx);
        Self {
            cfg: Arc::new(Mutex::new(cfg)),
            config_path,
            env: None,
            running: None,
            status: None,
            last_repaint: Instant::now(),
            error,
            notice: None,
        }
    }

    fn is_running(&self) -> bool {
        self.running.is_some()
    }

    fn start(&mut self) {
        let cfgc = self.cfg.lock().unwrap().clone();
        let base = exe_dir();
        let model_path = resolve(&base, &cfgc.model_path);
        if !model_path.exists() {
            self.error = Some(format!("模型不存在：{}", model_path.display()));
            return;
        }
        if self.env.is_none() {
            match ort::init().build() {
                Ok(env) => self.env = Some(env),
                Err(error) => {
                    self.error = Some(format!("ORT 环境创建失败：{error}"));
                    return;
                }
            }
        }
        let model = match Model::load(self.env.as_ref().unwrap(), &cfgc, &model_path) {
            Ok(model) => model,
            Err(error) => {
                self.error = Some(error.0);
                return;
            }
        };
        let backend = match output::make_backend(&cfgc) {
            Ok(backend) => backend,
            Err(error) => {
                self.error = Some(error.0);
                return;
            }
        };
        let press = hook::start();
        let dir_map = match strafe::parse_cfg(&resolve(&base, &cfgc.strafe_cfg_path)) {
            Some(map) => map,
            None => {
                self.notice = Some("autoexec.cfg 解析失败，使用内建默认方向映射".to_string());
                strafe::default_dir_map()
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(Status {
            backend: backend.name().to_string(),
            ..Status::default()
        }));
        let cfg_shared = Arc::clone(&self.cfg);
        let stop_shared = Arc::clone(&stop);
        let status_shared = Arc::clone(&status);
        let handle = std::thread::Builder::new()
            .name("engine".to_string())
            .spawn(move || {
                engine::run(
                    cfg_shared,
                    backend,
                    model,
                    stop_shared,
                    status_shared,
                    press,
                    dir_map,
                )
            })
            .expect("引擎线程");
        self.running = Some(Running { stop, handle });
        self.status = Some(status);
        self.error = None;
    }

    fn stop_engine(&mut self) {
        if let Some(running) = self.running.take() {
            running.stop.store(true, Ordering::Relaxed);
            let _ = running.handle.join();
        }
        self.status = None;
    }

    fn status_text(&self) -> String {
        let Some(status) = &self.status else {
            return "已停止".to_string();
        };
        let status = status.lock().unwrap();
        let mut text = format!(
            "运行中 · fps={:.0} · 推理={:.1}ms · 目标={} · {}",
            status.fps, status.infer_ms, status.targets, status.backend
        );
        if let Some(error) = &status.error {
            text.push_str(&format!(" · {error}"));
        }
        text
    }
}

impl Drop for App {
    fn drop(&mut self) {
        tray::remove();
    }
}

// ---------------------------------------------------------------- 参数行控件

fn row_num(
    ui: &mut egui::Ui,
    label: &str,
    cfg: &Arc<Mutex<Config>>,
    get: fn(&Config) -> f64,
    set: fn(&mut Config, f64),
) {
    let mut value = get(&cfg.lock().unwrap());
    ui.horizontal(|ui| {
        ui.label(label);
        let speed = if label.contains("ms") { 1.0 } else { 0.1 };
        if ui
            .add(egui::DragValue::new(&mut value).speed(speed))
            .changed()
        {
            set(&mut cfg.lock().unwrap(), value);
        }
    });
}

fn row_text(
    ui: &mut egui::Ui,
    label: &str,
    cfg: &Arc<Mutex<Config>>,
    get: fn(&Config) -> String,
    set: fn(&mut Config, String),
) {
    let mut value = get(&cfg.lock().unwrap());
    ui.horizontal(|ui| {
        ui.label(label);
        if ui.add(egui::TextEdit::singleline(&mut value).desired_width(220.0)).changed() {
            set(&mut cfg.lock().unwrap(), value);
        }
    });
}

fn row_combo(
    ui: &mut egui::Ui,
    label: &str,
    options: &[&str],
    cfg: &Arc<Mutex<Config>>,
    get: fn(&Config) -> String,
    set: fn(&mut Config, String),
) {
    let mut value = get(&cfg.lock().unwrap());
    ui.horizontal(|ui| {
        ui.label(label);
        egui::ComboBox::from_id_salt(label)
            .selected_text(&value)
            .show_ui(ui, |ui| {
                for option in options {
                    if ui.selectable_value(&mut value, option.to_string(), *option).changed() {
                        set(&mut cfg.lock().unwrap(), value.clone());
                    }
                }
            });
    });
}

fn row_bool(
    ui: &mut egui::Ui,
    label: &str,
    cfg: &Arc<Mutex<Config>>,
    get: fn(&Config) -> bool,
    set: fn(&mut Config, bool),
) {
    let mut value = get(&cfg.lock().unwrap());
    if ui.checkbox(&mut value, label).changed() {
        set(&mut cfg.lock().unwrap(), value);
    }
}

// ---------------------------------------------------------------- UI

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        tray::poll_minimize();
        if self.last_repaint.elapsed() >= Duration::from_millis(500) {
            self.last_repaint = Instant::now();
            ui.ctx().request_repaint();
        }
        let cfg = Arc::clone(&self.cfg);

        // ---- 顶栏：启动/停止 + 状态 + 保存/应用并重启 ----
        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.is_running() {
                    if ui.add_sized([88.0, 26.0], egui::Button::new("停止")).clicked() {
                        self.stop_engine();
                        self.notice = Some("已停止".to_string());
                    }
                } else if ui
                    .add_sized([88.0, 26.0], egui::Button::new("启动"))
                    .clicked()
                {
                    self.start();
                }
                ui.label(self.status_text());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("应用并重启").clicked() {
                        self.save();
                        self.stop_engine();
                        self.start();
                    }
                    if ui.button("保存配置").clicked() {
                        self.save();
                    }
                });
            });
        });

        if let Some(error) = self.error.take() {
            ui.colored_label(egui::Color32::from_rgb(220, 80, 80), error);
        }
        if let Some(notice) = self.notice.take() {
            ui.colored_label(egui::Color32::GRAY, notice);
        }

        // ---- 主体：单列可滚动参数分区 ----
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("瞄准");
                ui.horizontal(|ui| {
                    row_text(
                        ui,
                        "模型路径",
                        &cfg,
                        |c| c.model_path.clone(),
                        |c, v| c.model_path = v,
                    );
                    if ui.button("浏览…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_directory(exe_dir())
                            .add_filter("ONNX", &["onnx"])
                            .pick_file()
                        {
                            let mut locked = cfg.lock().unwrap();
                            locked.model_path = path.to_string_lossy().to_string();
                        }
                    }
                });
                row_combo(
                    ui,
                    "触发键",
                    &["left", "right", "side1", "side2", "none"],
                    &cfg,
                    |c| c.trigger_button.clone(),
                    |c, v| c.trigger_button = v,
                );
                row_combo(
                    ui,
                    "中心跟随键",
                    &["left", "right", "side1", "side2", "none"],
                    &cfg,
                    |c| c.trigger_button1.clone(),
                    |c, v| c.trigger_button1 = v,
                );
                row_num(
                    ui,
                    "中心带宽度(%)",
                    &cfg,
                    |c| c.center_follow_width_percent as f64,
                    |c, v| c.center_follow_width_percent = v as i32,
                );
                row_num(
                    ui,
                    "吸附强度(px)",
                    &cfg,
                    |c| c.aim_stick_max,
                    |c, v| c.aim_stick_max = v,
                );
                row_num(
                    ui,
                    "吸附范围(px)",
                    &cfg,
                    |c| c.aim_stick_range,
                    |c, v| c.aim_stick_range = v,
                );
                row_num(
                    ui,
                    "FOV 上限(px)",
                    &cfg,
                    |c| c.fov_limit,
                    |c, v| c.fov_limit = v,
                );
                row_num(
                    ui,
                    "ADS FOV(px)",
                    &cfg,
                    |c| c.fov_limit_ads,
                    |c, v| c.fov_limit_ads = v,
                );
                row_num(
                    ui,
                    "游戏灵敏度",
                    &cfg,
                    |c| c.game_sensitivity,
                    |c, v| c.game_sensitivity = v,
                );
                row_num(
                    ui,
                    "游戏 FOV",
                    &cfg,
                    |c| c.game_fov,
                    |c, v| c.game_fov = v,
                );
                row_num(
                    ui,
                    "Y 轴比例",
                    &cfg,
                    |c| c.y_movement_scale,
                    |c, v| c.y_movement_scale = v,
                );
                row_combo(
                    ui,
                    "选靶",
                    &["nearest", "largest"],
                    &cfg,
                    |c| c.target_select.clone(),
                    |c, v| c.target_select = v,
                );
                row_num(
                    ui,
                    "置信度",
                    &cfg,
                    |c| c.conf_t,
                    |c, v| c.conf_t = v,
                );
                row_num(
                    ui,
                    "IoU",
                    &cfg,
                    |c| c.iou_t,
                    |c, v| c.iou_t = v,
                );
                row_num(
                    ui,
                    "瞄准点 X",
                    &cfg,
                    |c| c.post_x,
                    |c, v| c.post_x = v,
                );
                row_num(
                    ui,
                    "瞄准点 Y",
                    &cfg,
                    |c| c.post_y,
                    |c, v| c.post_y = v,
                );

                ui.add_space(8.0);
                ui.heading("身法");
                row_bool(
                    ui,
                    "启用手法辅助",
                    &cfg,
                    |c| c.strafe_enabled,
                    |c, v| c.strafe_enabled = v,
                );
                ui.horizontal(|ui| {
                    row_text(
                        ui,
                        "绑定文件",
                        &cfg,
                        |c| c.strafe_cfg_path.clone(),
                        |c, v| c.strafe_cfg_path = v,
                    );
                    if ui.button("浏览…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_directory(exe_dir())
                            .pick_file()
                        {
                            cfg.lock().unwrap().strafe_cfg_path =
                                path.to_string_lossy().to_string();
                        }
                    }
                });
                row_bool(
                    ui,
                    "SOCD 后输入优先",
                    &cfg,
                    |c| c.strafe_snaptap,
                    |c, v| c.strafe_snaptap = v,
                );
                row_bool(
                    ui,
                    "Lurch 连发",
                    &cfg,
                    |c| c.strafe_lurch_enabled,
                    |c, v| c.strafe_lurch_enabled = v,
                );
                row_combo(
                    ui,
                    "Lurch 触发键",
                    &["Space", "C", "ShiftLeft", "ControlLeft"],
                    &cfg,
                    |c| c.strafe_lurch_trigger.clone(),
                    |c, v| c.strafe_lurch_trigger = v,
                );
                row_num(
                    ui,
                    "Lurch 按下(ms)",
                    &cfg,
                    |c| c.strafe_lurch_down_ms as f64,
                    |c, v| c.strafe_lurch_down_ms = v as i32,
                );
                row_num(
                    ui,
                    "Lurch 松开(ms)",
                    &cfg,
                    |c| c.strafe_lurch_gap_ms as f64,
                    |c, v| c.strafe_lurch_gap_ms = v as i32,
                );
                row_bool(
                    ui,
                    "连跳",
                    &cfg,
                    |c| c.strafe_turbo_jump_enabled,
                    |c, v| c.strafe_turbo_jump_enabled = v,
                );
                row_combo(
                    ui,
                    "连跳触发键",
                    &["Space", "C", "ShiftLeft", "ControlLeft"],
                    &cfg,
                    |c| c.strafe_turbo_jump_key.clone(),
                    |c, v| c.strafe_turbo_jump_key = v,
                );
                row_num(
                    ui,
                    "连跳按下(ms)",
                    &cfg,
                    |c| c.strafe_turbo_jump_down_ms as f64,
                    |c, v| c.strafe_turbo_jump_down_ms = v as i32,
                );
                row_num(
                    ui,
                    "连跳松开(ms)",
                    &cfg,
                    |c| c.strafe_turbo_jump_gap_ms as f64,
                    |c, v| c.strafe_turbo_jump_gap_ms = v as i32,
                );

                ui.add_space(8.0);
                ui.heading("系统");
                row_combo(
                    ui,
                    "输出后端",
                    &["sendinput", "kmnet"],
                    &cfg,
                    |c| c.output_backend.clone(),
                    |c, v| c.output_backend = v,
                );
                row_text(
                    ui,
                    "kmNet IP",
                    &cfg,
                    |c| c.kmnet_ip.clone(),
                    |c, v| c.kmnet_ip = v,
                );
                row_text(
                    ui,
                    "kmNet 端口",
                    &cfg,
                    |c| c.kmnet_port.clone(),
                    |c, v| c.kmnet_port = v,
                );
                row_text(
                    ui,
                    "kmNet MAC",
                    &cfg,
                    |c| c.kmnet_mac.clone(),
                    |c, v| c.kmnet_mac = v,
                );
                row_bool(
                    ui,
                    "kmNet 加密",
                    &cfg,
                    |c| c.kmnet_encrypted,
                    |c, v| c.kmnet_encrypted = v,
                );
                row_text(
                    ui,
                    "前台窗口关键字",
                    &cfg,
                    |c| c.foreground_window_keyword.clone(),
                    |c, v| c.foreground_window_keyword = v,
                );
                row_num(
                    ui,
                    "帧率上限",
                    &cfg,
                    |c| c.fps_limit,
                    |c, v| c.fps_limit = v,
                );
            });
        });
    }
}

impl App {
    fn save(&mut self) {
        let cfg = self.cfg.lock().unwrap();
        match cfg.save(&self.config_path) {
            Ok(()) => self.notice = Some("配置已保存".to_string()),
            Err(error) => self.error = Some(format!("配置保存失败：{error}")),
        }
    }
}

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([860.0, 680.0])
            .with_title("thread_aim 控制台"),
        ..Default::default()
    };
    eframe::run_native("thread_aim", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
