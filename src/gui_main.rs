//! 图形控制台（egui/eframe）。
//!
//! 一个窗口完成全部操作：顶部启动/停止与全局操作，中部按功能分四个页签
//! （瞄准 / 身法 / 检测 / 系统）。配置约定与 CLI 一致：读写 exe 同目录的
//! `_config.json`；相对 MODEL_PATH 按配置文件所在目录解析。
//!
//! 「应用并重启」= 保存当前参数到 _config.json 并重建引擎（含重新加载模型）。
//! 引擎在后台线程运行，主循环每秒把状态快照写入共享的 `EngineStatus`，
//! 本窗口以 2Hz 读取显示。
//!
//! 最小化行为：点标题栏最小化按钮（或 Win+D 最小化本窗口）时窗口隐藏到
//! 系统托盘；单击/双击托盘图标恢复窗口，右键托盘图标弹出菜单（显示主窗口 /
//! 退出）。托盘通过子类化窗口过程 + Shell_NotifyIconW 实现，全部操作都在
//! UI 线程上发生。

// 无控制台子系统：双击启动不闪黑框；诊断输出经重定向仍可见。
#![windows_subsystem = "windows"]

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
        MF_STRING, SetForegroundWindow, SetWindowLongPtrW, ShowWindow, SW_HIDE, SW_RESTORE,
        TrackPopupMenu, TPM_RIGHTBUTTON, WNDPROC, WM_APP, WM_COMMAND, WM_LBUTTONDBLCLK,
        WM_LBUTTONUP, WM_RBUTTONUP,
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

    /// 托盘图标数据：精简布局（288 字节，与 PowerShell 验证成功的结构一致）。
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
            // 到 szTip 末尾为止的前缀布局大小（296）；shell 按 cbSize 读取，
            // 实测 288 与完整 976 都被拒绝，296 与 PowerShell 验证值一致。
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
        eprintln!(
            "[tray] add_icon ok={ok} last_error={:?}",
            windows::Win32::Foundation::GetLastError()
        );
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
        eprintln!("[tray] hwnd={hwnd:?} added={added}");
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
            eprintln!("[tray] icon added on retry");
        }
    }

    unsafe fn restore(state: &mut State) {
        let _ = ShowWindow(state.hwnd, SW_RESTORE);
        let _ = SetForegroundWindow(state.hwnd);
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
                // 最小化 → 立即隐藏到托盘（消息驱动，不依赖 egui 重绘）。
                if (lparam.0 as u32 & 0xFFFF) == 0 && !state.hidden {
                    let _ = ShowWindow(state.hwnd, SW_HIDE);
                    state.hidden = true;
                }
                CallWindowProcW(state.orig_proc, hwnd, msg, wparam, lparam)
            }
            _ => CallWindowProcW(state.orig_proc, hwnd, msg, wparam, lparam),
        }
    }

    /// 每帧调用：窗口被最小化 → 隐藏到托盘（图标点击可恢复）。
    pub fn poll_minimize() {
        unsafe {
            // 窗口句柄失效（eframe/winit 重建窗口）→ 丢弃旧状态重新安装。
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
    /// 当前页签：0 瞄准 / 1 身法 / 2 检测 / 3 系统。
    tab: usize,
}

impl AimApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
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
            tab: 0,
        };
        tray::init(&cc.egui_ctx);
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

impl Drop for AimApp {
    fn drop(&mut self) {
        tray::remove();
    }
}

// ---------------------------------------------------------------- UI

impl eframe::App for AimApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_engine();
        tray::poll_minimize();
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

        // ---- 顶栏：启动/停止 + 状态 + 全局操作 ----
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
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_sized([90.0, 26.0], egui::Button::new("保存配置"))
                        .on_hover_text("只写 _config.json，不影响正在运行的引擎")
                        .clicked()
                    {
                        self.save_config();
                    }
                    if ui
                        .add_sized([100.0, 26.0], egui::Button::new("应用并重启"))
                        .on_hover_text("保存参数到 _config.json；引擎在运行则用新参数重启（含重新加载模型）")
                        .clicked()
                    {
                        self.apply_and_restart();
                    }
                });
            });
        });

        // ---- 功能页签 ----
        const TABS: [&str; 4] = ["瞄准", "身法", "检测", "系统"];
        egui::Panel::top("tab_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                for (index, name) in TABS.iter().enumerate() {
                    if ui.selectable_label(self.tab == index, *name).clicked() {
                        self.tab = index;
                    }
                }
                ui.separator();
                ui.label(match self.tab {
                    1 => "身法助手：触发键急停顿挫（lurch）+ turbo 跳蹲/近战 + 方向合成。",
                    2 => "检测与目标筛选（YOLOR ONNX 输出后处理）。",
                    3 => "模型、抓屏、输出后端与窗口门控。",
                    _ => "吸附瞄准：离目标越近吸附越强，越远越弱。",
                });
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

        // ---- 中部：当前页签内容 ----
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            1 => self.strafe_page(ui),
            2 => self.detect_page(ui),
            3 => self.system_page(ui),
            _ => self.aim_page(ui),
        });
    }
}

// ---------------------------------------------------------------- 页签内容

impl AimApp {
    /// 瞄准页：触发、吸附手感、中心左键跟随、横移补偿。
    fn aim_page(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(
                "吸附曲线：距离越近 move 越大（上限 AIM_STICK_MAX），越远越接近 0。\n\
                 真正动鼠标需要：游戏窗口在前台且标题含关键字 + 光标隐藏 + 按住触发键。",
            );
            ui.add_space(6.0);

            ui.group(|ui| {
                ui.heading("吸附手感");
                egui::Grid::new("aim_grid")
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
                        row_num!(
                            ui,
                            "AIM_STICK_MAX（近距离吸附 px）",
                            &mut self.cfg.aim_stick_max,
                            1.0..=100.0,
                            speed 0.5
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "AIM_STICK_RANGE（衰减范围 px）",
                            &mut self.cfg.aim_stick_range,
                            1.0..=500.0,
                            speed 1.0
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "GAME_FOV",
                            &mut self.cfg.game_fov,
                            60.0..=150.0,
                            speed 0.5
                        );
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
                            "Y_MOVEMENT_SCALE",
                            &mut self.cfg.y_movement_scale,
                            0.1..=4.0,
                            speed 0.05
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

            ui.group(|ui| {
                ui.heading("中心左键跟随");
                egui::Grid::new("center_click_grid")
                    .num_columns(2)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        row_combo!(
                            ui,
                            "trigger_button1",
                            "TRIGGER_BUTTON1（中心左键）",
                            &mut self.cfg.trigger_button1,
                            ["side2", "side1", "left", "right", "none"]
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
        });
    }

    /// 身法页：总开关与按键、lurch 顿挫、turbo 跳。
    fn strafe_page(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(
                "STRAFE_KEY_MODE=cfg：由本程序合成 WASD/对角键（配合游戏绑定 U/Y/I/H 等），\n\
                 wasd：不合成方向键，只做 lurch 顿挫与 turbo 跳。\n\
                 键名写法与 TRIGGER_BUTTON 一致（left/right/side1/side2/字母/数字/功能键）。",
            );
            ui.add_space(6.0);

            ui.group(|ui| {
                ui.heading("总开关与按键");
                egui::Grid::new("strafe_master_grid")
                    .num_columns(2)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        ui.checkbox(
                            &mut self.cfg.strafe_helper_enabled,
                            "STRAFE_HELPER_ENABLED（启用身法助手线程）",
                        );
                        ui.end_row();
                        row_combo!(
                            ui,
                            "strafe_key_mode",
                            "STRAFE_KEY_MODE",
                            &mut self.cfg.strafe_key_mode,
                            ["cfg", "wasd"]
                        );
                        ui.end_row();
                        row_text!(ui, "STRAFE_START_HOTKEY（开）", &mut self.cfg.strafe_start_hotkey);
                        ui.end_row();
                        row_text!(ui, "STRAFE_STOP_HOTKEY（关）", &mut self.cfg.strafe_stop_hotkey);
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_DIRECTION_DEBOUNCE_MS",
                            &mut self.cfg.strafe_direction_debounce_ms,
                            0..=200i32
                        );
                        ui.end_row();
                    });
            });

            ui.group(|ui| {
                ui.heading("lurch 急停顿挫");
                egui::Grid::new("strafe_lurch_grid")
                    .num_columns(2)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        ui.checkbox(
                            &mut self.cfg.strafe_lurch_enabled,
                            "STRAFE_LURCH_ENABLED",
                        );
                        ui.end_row();
                        row_text!(
                            ui,
                            "STRAFE_LURCH_TRIGGER（触发键）",
                            &mut self.cfg.strafe_lurch_trigger
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_LURCH_START_DELAY_MS",
                            &mut self.cfg.strafe_lurch_start_delay_ms,
                            0..=2000i32
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_LURCH_DELAY_MS（循环间隔）",
                            &mut self.cfg.strafe_lurch_delay_ms,
                            0..=500i32
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_LURCH_DOWN_MS（按下时长）",
                            &mut self.cfg.strafe_lurch_down_ms,
                            0..=500i32
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_LURCH_TRAIL_MS（松键余韵）",
                            &mut self.cfg.strafe_lurch_trail_ms,
                            0..=500i32
                        );
                        ui.end_row();
                    });
            });

            ui.group(|ui| {
                ui.heading("turbo 跳（含帮蹲/近战）");
                egui::Grid::new("strafe_turbo_grid")
                    .num_columns(2)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        ui.checkbox(
                            &mut self.cfg.strafe_turbo_jump_enabled,
                            "STRAFE_TURBO_JUMP_ENABLED",
                        );
                        ui.end_row();
                        row_text!(ui, "STRAFE_TURBO_JUMP_KEY", &mut self.cfg.strafe_turbo_jump_key);
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_TURBO_JUMP_START_DELAY_MS",
                            &mut self.cfg.strafe_turbo_jump_start_delay_ms,
                            0..=2000i32
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_TURBO_JUMP_DELAY_MS（循环间隔）",
                            &mut self.cfg.strafe_turbo_jump_delay_ms,
                            0..=500i32
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_TURBO_JUMP_DOWN_MS（按下时长）",
                            &mut self.cfg.strafe_turbo_jump_down_ms,
                            0..=500i32
                        );
                        ui.end_row();
                        ui.checkbox(
                            &mut self.cfg.strafe_turbo_jump_crouch_enabled,
                            "STRAFE_TURBO_JUMP_CROUCH_ENABLED（帮蹲）",
                        );
                        ui.end_row();
                        ui.checkbox(
                            &mut self.cfg.strafe_turbo_melee_enabled,
                            "STRAFE_TURBO_MELEE_ENABLED（近战 V）",
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "STRAFE_TURBO_MELEE_START_DELAY_MS",
                            &mut self.cfg.strafe_turbo_melee_start_delay_ms,
                            0..=2000i32
                        );
                        ui.end_row();
                    });
            });
        });
    }

    /// 检测页：类别阈值、框内瞄准点、目标筛选、FOV 限制。
    fn detect_page(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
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
                        row_num!(
                            ui,
                            "POST_X（框内瞄准点）",
                            &mut self.cfg.post_x,
                            0.0..=1.0,
                            speed 0.01
                        );
                        ui.end_row();
                        row_num!(
                            ui,
                            "POST_Y（框内瞄准点）",
                            &mut self.cfg.post_y,
                            0.0..=1.0,
                            speed 0.01
                        );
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
        });
    }

    /// 系统页：模型、屏幕抓屏、输出后端、窗口门控。
    fn system_page(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.group(|ui| {
                ui.heading("模型与推理");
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
                        ui.checkbox(&mut self.cfg.input_255, "INPUT_255（输入 0..255）");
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
                ui.label("提示：EXECUTION_PROVIDER=auto 时优先 DirectML，\n不可用则回退 CPU 并警告。");
            });

            ui.group(|ui| {
                ui.heading("屏幕与抓屏");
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
                            "MIN_MOVE_PX（最小移动死区）",
                            &mut self.cfg.min_move_px,
                            0.0..=20.0,
                            speed 0.1
                        );
                        ui.end_row();
                    });
            });

            ui.group(|ui| {
                ui.heading("输出后端");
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

            ui.group(|ui| {
                ui.heading("窗口门控");
                egui::Grid::new("gate_grid")
                    .num_columns(2)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        row_text!(
                            ui,
                            "FOREGROUND_WINDOW_KEYWORD",
                            &mut self.cfg.foreground_window_keyword
                        );
                        ui.end_row();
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
