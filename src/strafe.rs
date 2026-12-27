//! 身法辅助（旧版 `strafe_helper.cpp` 的第一性原理移植）。
//!
//! 线程布局：
//! - **钩子线程（与 worker 同线程）**：`WH_KEYBOARD_LL` 低级键盘钩子记录
//!   物理键状态（WASD / Ctrl / 触发键 / 启停热键）。合成事件用 `dwExtraInfo`
//!   标记区分，玩家物理按键与程序合成键不会互相污染（旧版 kSyntheticTag 语义）；
//! - **worker 循环**：1ms 节拍轮询消息泵 + 相位机：
//!   - **lurch（帮蹲连发）**：按住触发键 → 延迟 `STRAFE_LURCH_START_DELAY_MS`
//!     后进入脉冲周期（按下 `DOWN_MS` / 松开 `DELAY_MS` 交替）；按下相位发送
//!     “当前有效对角”（W/S 取一 + A/D 取一，松开后的余韵 `TRAIL_MS` 内仍参与）；
//!   - **turbo jump（连跳）**：按住 turbo 键 → 延迟后自动跳跃周期连发；激活期间
//!     自动按住蹲（玩家自己按蹲时让位，松开即恢复，避免卡蹲断链）；
//!   - **帮近战**：turbo 激活后延迟按一下 V；
//!   - **方向防抖**：物理方向变化稳定 `DEBOUNCE_MS` 后才应用到合成状态
//!     （antimicro stickDelay 语义，防身法连按时的中间抖动）。
//! - **键模式**：`cfg` = 物理 WASD/Space 映射到 Apex cfg 绑定键
//!   （W=O S=P A=K D=L，对角 U/Y/I/H，跳 J）；`wasd` = 直接脉冲 WASD 与跳跃键。
//!
//! 门控：与瞄准引擎一致——前台窗口关键字匹配才生效（cfg 模式只看匹配；
//! wasd 模式还需 `STRAFE_HELPER_ENABLED`）。引擎每帧调用 `update()` 热更新参数。

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::UI::Input::KeyboardAndMouse::{
    MapVirtualKeyW, MAPVK_VK_TO_VSC, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT,
    KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, VIRTUAL_KEY,
};
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, KBDLLHOOKSTRUCT, MSG,
    PeekMessageW, PM_REMOVE, SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx,
    WH_KEYBOARD_LL,
};
use windows::Win32::Foundation::HINSTANCE;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::core::PCWSTR;

use crate::config::Config;
use crate::keys;
use crate::window::ForegroundGate;
use crate::timing::wait_until_precise;

/// 合成事件 dwExtraInfo 标记（旧版 kSyntheticTag）：钩子据此区分物理键与
/// 程序合成键，玩家自己的按键与帮蹲/连发合成键互不污染。
const SYNTHETIC_TAG: usize = 0x5348524c5055454e;

const WM_KEYDOWN: u32 = 0x0100;
const WM_SYSKEYDOWN: u32 = 0x0104;
const WM_KEYUP: u32 = 0x0101;
const WM_SYSKEYUP: u32 = 0x0105;

const VK_CONTROL: i32 = 0x11;
const VK_LCONTROL: i32 = 0xA2;
const VK_RCONTROL: i32 = 0xA3;
const VK_V: i32 = 0x56;

/// worker 运行期参数（引擎每帧 `update()` 热写入）。
#[derive(Clone)]
struct Params {
    enabled: bool,
    key_mode_cfg: bool,
    start_hotkey: i32,
    stop_hotkey: i32,
    debounce_ms: i32,
    lurch_enabled: bool,
    lurch_trigger: i32,
    lurch_start_delay_ms: i32,
    lurch_delay_ms: i32,
    lurch_down_ms: i32,
    lurch_trail_ms: i32,
    turbo_enabled: bool,
    turbo_key: i32,
    turbo_start_delay_ms: i32,
    turbo_delay_ms: i32,
    turbo_down_ms: i32,
    turbo_crouch: bool,
    melee_enabled: bool,
    melee_start_delay_ms: i32,
    foreground_keyword: String,
}

fn params_from_config(cfg: &Config) -> Params {
    Params {
        enabled: cfg.strafe_helper_enabled,
        key_mode_cfg: cfg.strafe_key_mode != "wasd",
        start_hotkey: keys::key_name_to_vk(&cfg.strafe_start_hotkey),
        stop_hotkey: keys::key_name_to_vk(&cfg.strafe_stop_hotkey),
        debounce_ms: cfg.strafe_direction_debounce_ms,
        lurch_enabled: cfg.strafe_lurch_enabled,
        lurch_trigger: keys::key_name_to_vk(&cfg.strafe_lurch_trigger),
        lurch_start_delay_ms: cfg.strafe_lurch_start_delay_ms,
        lurch_delay_ms: cfg.strafe_lurch_delay_ms,
        lurch_down_ms: cfg.strafe_lurch_down_ms,
        lurch_trail_ms: cfg.strafe_lurch_trail_ms,
        turbo_enabled: cfg.strafe_turbo_jump_enabled,
        turbo_key: keys::key_name_to_vk(&cfg.strafe_turbo_jump_key),
        turbo_start_delay_ms: cfg.strafe_turbo_jump_start_delay_ms,
        turbo_delay_ms: cfg.strafe_turbo_jump_delay_ms,
        turbo_down_ms: cfg.strafe_turbo_jump_down_ms,
        turbo_crouch: cfg.strafe_turbo_jump_crouch_enabled,
        melee_enabled: cfg.strafe_turbo_melee_enabled,
        melee_start_delay_ms: cfg.strafe_turbo_melee_start_delay_ms,
        foreground_keyword: cfg.foreground_window_keyword.clone(),
    }
}

// 钩子回调无法捕获闭包，共享状态经 OnceLock 静态发布（worker 线程独占读取方）。
static PARAMS: OnceLock<Mutex<Params>> = OnceLock::new();
static PHYSICAL: OnceLock<Arc<[AtomicBool; 256]>> = OnceLock::new();
static TRIGGER_DOWN: OnceLock<Arc<AtomicBool>> = OnceLock::new();
/// lurch 触发键 VK 缓存（钩子 up 边沿判定用；update() 热更新）。
static TRIGGER_VK: AtomicI32 = AtomicI32::new(0);
/// 启停热键覆盖：0 = 无（跟配置），1 = 强制开，2 = 强制关。
/// 热键切换的是运行期状态，引擎每帧写回的 params.enabled 不应覆盖它。
static HOTKEY_OVERRIDE: AtomicI32 = AtomicI32::new(0);

fn physical() -> Arc<[AtomicBool; 256]> {
    Arc::clone(PHYSICAL.get().expect("strafe initialized"))
}

fn set_physical_slot(physical: &[AtomicBool; 256], vk: i32, down: bool) {
    if vk > 0 && vk < 256 {
        physical[vk as usize].store(down, Ordering::Relaxed);
    }
    // Ctrl 左/右/通用三个槽位同步（帮蹲查询不漏物理按键，旧版语义）。
    if vk == VK_CONTROL || vk == VK_LCONTROL || vk == VK_RCONTROL {
        for slot in [VK_CONTROL, VK_LCONTROL, VK_RCONTROL] {
            physical[slot as usize].store(down, Ordering::Relaxed);
        }
    }
}

unsafe extern "system" fn hook_proc(
    code: i32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if code >= 0 {
        let kbd = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
        let vk = kbd.vkCode as i32;
        let synthetic = kbd.dwExtraInfo == SYNTHETIC_TAG;
        let msg = wparam.0 as u32;
        if !synthetic && vk > 0 && vk < 256 {
            let down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
            let up = msg == WM_KEYUP || msg == WM_SYSKEYUP;
            if down || up {
                let ph = physical();
                let was_down = ph[vk as usize].load(Ordering::Relaxed);
                set_physical_slot(&ph, vk, down);
                if down && !was_down {
                    let mut params = PARAMS
                        .get()
                        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
                    if let Some(params) = params.as_deref_mut() {
                        // 启停热键：按下边沿切换总开关。
                        if vk == params.start_hotkey && params.start_hotkey > 0 {
                            HOTKEY_OVERRIDE.store(1, Ordering::Relaxed);
                        } else if vk == params.stop_hotkey && params.stop_hotkey > 0 {
                            HOTKEY_OVERRIDE.store(2, Ordering::Relaxed);
                        }
                        // lurch 触发键启动时间（边沿）。
                        if vk == params.lurch_trigger {
                            TRIGGER_DOWN.get().unwrap().store(true, Ordering::Relaxed);
                            TRIGGER_STARTED.get().unwrap().store(now_millis(), Ordering::Relaxed);
                        }
                    }
                }
                if up {
                    let cached = TRIGGER_VK.load(Ordering::Relaxed);
                    if cached > 0 && vk == cached {
                        TRIGGER_DOWN.get().unwrap().store(false, Ordering::Relaxed);
                        TRIGGER_STARTED.get().unwrap().store(0, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

static TRIGGER_STARTED: OnceLock<Arc<AtomicI64>> = OnceLock::new();

fn now_millis() -> i64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let epoch = EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_millis() as i64
}

fn opposite_wasd(vk: i32) -> i32 {
    match vk {
        0x57 => 0x53, // W→S
        0x53 => 0x57, // S→W
        0x41 => 0x44, // A→D
        0x44 => 0x41, // D→A
        _ => 0,
    }
}

const WASD: [i32; 4] = [0x57, 0x41, 0x53, 0x44];
/// cfg 模式方向键映射：W=O S=P A=K D=L；对角 W+A=Y W+D=U S+A=I S+D=H。
const CFG_DIR: [i32; 8] = [0x4F, 0x50, 0x4B, 0x4C, 0x55, 0x59, 0x49, 0x48];
const CFG_JUMP: i32 = 0x4A; // J

/// 物理方向组合 → cfg 绑定键（纵向一 + 横向一，对角优先）。
fn map_cfg_direction_keys(keys: &mut Vec<i32>) {
    let mut forward = false;
    let mut backward = false;
    let mut left = false;
    let mut right = false;
    for key in keys.iter() {
        match key {
            0x57 => forward = true,
            0x53 => backward = true,
            0x41 => left = true,
            0x44 => right = true,
            _ => {}
        }
    }
    keys.clear();
    if forward && left {
        keys.push(0x59); // Y
    } else if forward && right {
        keys.push(0x55); // U
    } else if backward && left {
        keys.push(0x49); // I
    } else if backward && right {
        keys.push(0x48); // H
    } else if forward {
        keys.push(0x4F); // O
    } else if backward {
        keys.push(0x50); // P
    } else if left {
        keys.push(0x4B); // K
    } else if right {
        keys.push(0x4C); // L
    }
}

/// 发送一组按键（scancode + 合成标记）。返回是否全部送达。
fn send_keys(vks: &[i32], down: bool) -> bool {
    if vks.is_empty() {
        return true;
    }
    let inputs: Vec<INPUT> = vks
        .iter()
        .map(|&vk| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk as u16),
                    wScan: unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u16,
                    dwFlags: KEYBD_EVENT_FLAGS(if down {
                        KEYEVENTF_SCANCODE.0
                    } else {
                        KEYEVENTF_SCANCODE.0 | KEYEVENTF_KEYUP.0
                    }),
                    time: 0,
                    dwExtraInfo: SYNTHETIC_TAG,
                },
            },
        })
        .collect();
    let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };
    sent as usize == inputs.len()
}

/// 帮蹲 Ctrl 专用管理（不走通用 reconcile）：区分“程序合成 Ctrl”与玩家
/// 物理 Ctrl；玩家自己按蹲时让位，松开即恢复（旧版 update_assist_crouch）。
fn update_assist_crouch(want_down: bool, helper_crouch: &AtomicBool) {
    if helper_crouch.load(Ordering::Relaxed) == want_down {
        return;
    }
    if send_keys(&[VK_LCONTROL], want_down) {
        helper_crouch.store(want_down, Ordering::Relaxed);
    }
}

/// 身法辅助句柄：钩子 + worker 线程；引擎每帧 `update()` 热更新参数。
pub struct StrafeHelper {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl StrafeHelper {
    pub fn start(cfg: &Config) -> StrafeHelper {
        let params = params_from_config(cfg);
        let physical: Arc<[AtomicBool; 256]> =
            Arc::new(core::array::from_fn(|_| AtomicBool::new(false)));
        let trigger_down = Arc::new(AtomicBool::new(false));
        let trigger_started = Arc::new(AtomicI64::new(0));
        let helper_crouch = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        TRIGGER_VK.store(params.lurch_trigger, Ordering::Relaxed);
        let _ = PARAMS.set(Mutex::new(params));
        let _ = PHYSICAL.set(Arc::clone(&physical));
        let _ = TRIGGER_DOWN.set(Arc::clone(&trigger_down));
        let _ = TRIGGER_STARTED.set(Arc::clone(&trigger_started));
        let stop_thread = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("strafe".to_string())
            .spawn(move || worker(physical, trigger_down, trigger_started, helper_crouch, stop_thread))
            .expect("spawn strafe thread");
        StrafeHelper {
            stop,
            thread: Some(thread),
        }
    }

    /// 引擎主循环每帧调用：把最新配置写入运行期参数（含前台关键字）。
    pub fn update(&self, cfg: &Config) {
        let next = params_from_config(cfg);
        TRIGGER_VK.store(next.lurch_trigger, Ordering::Relaxed);
        if let Some(mutex) = PARAMS.get() {
            *mutex.lock().unwrap_or_else(|e| e.into_inner()) = next;
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// worker：消息泵 + 相位机 + reconcile（旧版 worker_thread_main 的移植）。
fn worker(
    physical: Arc<[AtomicBool; 256]>,
    trigger_down: Arc<AtomicBool>,
    trigger_started: Arc<AtomicI64>,
    helper_crouch: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let hook = unsafe {
        SetWindowsHookExW(
            WH_KEYBOARD_LL,
            Some(hook_proc),
            GetModuleHandleW(PCWSTR::null())
                .ok()
                .map(|h| HINSTANCE(h.0)),
            0,
        )
    };

    let mut keyword = String::new();
    let mut gate = ForegroundGate::new("");
    let mut prev_physical = [false; 256];
    let mut trail_until_ms = [0i64; 256];
    let mut app_down = [false; 256];
    // 方向防抖状态（antimicro stickDelay）。
    let mut debounced = [false; 256];
    let mut debounce_locked = [false; 256];
    let mut debounce_until_ms = [0i64; 256];

    // 相位机状态。
    let mut trig_was_down = false;
    let mut lurch_active = false;
    let mut lurch_phase_down = false;
    let mut lurch_next = Instant::now();
    let mut turbo_was_down = false;
    let mut turbo_started_ms = 0i64;
    let mut turbo_active = false;
    let mut turbo_phase_down = false;
    let mut turbo_next = Instant::now();
    let mut melee_fired = false;
    let mut melee_done = false;
    let mut melee_next = Instant::now();

    while !stop.load(Ordering::Relaxed) {
        // 消息泵：LL 钩子回调在派发期间同步执行。
        let mut msg = MSG::default();
        while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        let params = PARAMS
            .get()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).clone())
            .unwrap_or_else(Params::disabled);
        if params.foreground_keyword != keyword {
            keyword = params.foreground_keyword.clone();
            gate = ForegroundGate::new(&keyword);
        }
        let now = Instant::now();
        let now_ms = now_millis();
        let gate_match = gate.foreground_matches();
        let strafe_enabled = match HOTKEY_OVERRIDE.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => params.enabled,
        };
        let active = if params.key_mode_cfg {
            gate_match
        } else {
            strafe_enabled && gate_match
        };

        // ---- 触发键边沿与启动时间 ----
        let trig_down = params.lurch_trigger > 0
            && trigger_down.load(Ordering::Relaxed)
            && physical[params.lurch_trigger as usize].load(Ordering::Relaxed);
        if trig_down && !trig_was_down {
            trigger_started.store(now_ms, Ordering::Relaxed);
        } else if !trig_down && trig_was_down {
            trigger_started.store(0, Ordering::Relaxed);
        }
        trig_was_down = trig_down;
        let turbo_down = params.turbo_key > 0
            && physical[params.turbo_key as usize].load(Ordering::Relaxed);
        if turbo_down && !turbo_was_down {
            turbo_started_ms = now_ms;
        } else if !turbo_down && turbo_was_down {
            turbo_started_ms = 0;
        }
        turbo_was_down = turbo_down;

        // ---- 方向键松开边沿 → lurch 余韵 ----
        for vk in WASD {
            let down = physical[vk as usize].load(Ordering::Relaxed);
            if prev_physical[vk as usize] && !down && lurch_active && params.lurch_trail_ms > 0 {
                trail_until_ms[vk as usize] = now_ms + params.lurch_trail_ms as i64;
            }
            prev_physical[vk as usize] = down;
        }

        // ---- 方向防抖：物理方向稳定 debounce_ms 后才应用到合成状态 ----
        for vk in WASD {
            let phys = physical[vk as usize].load(Ordering::Relaxed);
            if phys == debounced[vk as usize] {
                debounce_locked[vk as usize] = false;
                continue;
            }
            if params.debounce_ms <= 0 {
                debounced[vk as usize] = phys;
                debounce_locked[vk as usize] = false;
                continue;
            }
            if !debounce_locked[vk as usize] {
                debounce_locked[vk as usize] = true;
                debounce_until_ms[vk as usize] = now_ms + params.debounce_ms as i64;
            } else if now_ms >= debounce_until_ms[vk as usize] {
                debounced[vk as usize] = phys;
                debounce_locked[vk as usize] = false;
            }
        }

        // ---- lurch 相位机 ----
        let lurch_requested = active && lurch_enabled_check(&params) && strafe_enabled && trig_down;
        let lurch_started = trigger_started.load(Ordering::Relaxed);
        let lurch_should_run = lurch_requested
            && lurch_started > 0
            && now_ms - lurch_started >= params.lurch_start_delay_ms as i64;
        if !lurch_should_run {
            if lurch_active {
                lurch_active = false;
                lurch_phase_down = false;
                trail_until_ms = [0; 256];
            }
        } else if !lurch_active {
            lurch_active = true;
            lurch_phase_down = false;
            lurch_next = now;
        }
        if lurch_active && now >= lurch_next {
            if lurch_phase_down {
                lurch_phase_down = false;
                lurch_next = now + Duration::from_millis(params.lurch_delay_ms as u64);
            } else {
                lurch_phase_down = true;
                lurch_next = now + Duration::from_millis(params.lurch_down_ms as u64);
            }
        }

        // ---- turbo jump 相位机 ----
        let turbo_requested = active && params.turbo_enabled && strafe_enabled && turbo_down;
        if !turbo_requested {
            if turbo_active {
                turbo_active = false;
                turbo_phase_down = false;
            }
        } else if !turbo_active {
            if turbo_started_ms > 0
                && now_ms - turbo_started_ms >= params.turbo_start_delay_ms as i64
            {
                turbo_active = true;
                turbo_phase_down = false;
                turbo_next = now;
            }
        }
        if turbo_active && now >= turbo_next {
            if turbo_phase_down {
                turbo_phase_down = false;
                turbo_next = now + Duration::from_millis(params.turbo_delay_ms as u64);
            } else {
                turbo_phase_down = true;
                turbo_next = now + Duration::from_millis(params.turbo_down_ms as u64);
            }
        }

        // ---- 连跳帮近战 ----
        if !turbo_active {
            melee_fired = false;
            melee_done = false;
        } else if !melee_fired && params.melee_enabled {
            melee_fired = true;
            melee_next = now + Duration::from_millis(params.melee_start_delay_ms as u64);
        }
        if melee_fired && !melee_done && now >= melee_next {
            send_keys(&[VK_V], true);
            send_keys(&[VK_V], false);
            melee_done = true;
        }

        // ---- 期望状态计算 ----
        let mut desired = [false; 256];
        if active {
            let mut held: Vec<i32> = WASD
                .iter()
                .copied()
                .filter(|vk| debounced[vk.as_index()])
                .collect();
            if lurch_active && params.lurch_trail_ms > 0 {
                trail_fill(&mut held, &physical, &trail_until_ms, now_ms);
            }
            if params.key_mode_cfg {
                map_cfg_direction_keys(&mut held);
            }
            if lurch_active && lurch_phase_down {
                // 按下相位：脉冲“当前有效对角”（held 已含余韵补全）。
                for vk in &held {
                    desired[vk.as_index()] = true;
                }
            } else {
                for vk in &held {
                    desired[vk.as_index()] = true;
                }
                // 非 lurch 期间：物理方向直接同步（cfg 模式为映射键）。
            }
            // 跳跃：turbo 激活时跟 turbo 相位，否则跟物理键（映射到 cfg J）。
            let jump = if params.key_mode_cfg { CFG_JUMP } else { params.turbo_key };
            if jump > 0 {
                desired[jump.as_index()] = if turbo_active {
                    turbo_phase_down
                } else {
                    turbo_down
                };
            }
        }

        // ---- 帮蹲：turbo 激活且启用时自动按住，玩家物理按蹲让位 ----
        let player_crouch = physical[VK_CONTROL as usize].load(Ordering::Relaxed)
            || physical[VK_LCONTROL as usize].load(Ordering::Relaxed)
            || physical[VK_RCONTROL as usize].load(Ordering::Relaxed);
        let want_crouch = turbo_active && params.turbo_crouch && !player_crouch;
        update_assist_crouch(want_crouch, &helper_crouch);

        // ---- reconcile：差异发送（先松后按，合成标记）----
        let managed: Vec<i32> = if params.key_mode_cfg {
            CFG_DIR
                .iter()
                .chain(std::iter::once(&CFG_JUMP))
                .copied()
                .filter(|vk| *vk > 0 && *vk < 256)
                .collect()
        } else {
            WASD
                .iter()
                .chain(std::iter::once(&params.turbo_key))
                .copied()
                .filter(|vk| *vk > 0 && *vk < 256)
                .collect()
        };
        let mut release = Vec::new();
        let mut press = Vec::new();
        for vk in &managed {
            let want = desired[vk.as_index()];
            if app_down[vk.as_index()] == want {
                continue;
            }
            if want {
                press.push(*vk);
            } else {
                release.push(*vk);
            }
        }
        if !release.is_empty() && send_keys(&release, false) {
            for vk in &release {
                app_down[vk.as_index()] = false;
            }
        }
        if !press.is_empty() && send_keys(&press, true) {
            for vk in &press {
                app_down[vk.as_index()] = true;
            }
        }

        // ---- 下一轮唤醒时刻 ----
        let mut next_wake = now + Duration::from_millis(1);
        if lurch_active {
            next_wake = next_wake.min(lurch_next);
        }
        if turbo_active {
            next_wake = next_wake.min(turbo_next);
        }
        if melee_fired && !melee_done {
            next_wake = next_wake.min(melee_next);
        }
        wait_until_precise(next_wake);
    }

    if let Ok(hook) = hook {
        unsafe {
            let _ = UnhookWindowsHookEx(hook);
        }
    }
}

/// lurch 是否被请求（enabled 检查与 params 同构，单独函数便于阅读）。
fn lurch_enabled_check(params: &Params) -> bool {
    params.lurch_enabled
}

/// `as_index`：i32 VK → 数组下标（调用点已保证 0..256）。
trait VkIndex {
    fn as_index(&self) -> usize;
}
impl VkIndex for i32 {
    fn as_index(&self) -> usize {
        *self as usize
    }
}

impl Params {
    fn disabled() -> Params {
        params_from_config(&Config::default())
    }
}

/// 余韵补全：held 之外，已松开但仍在余韵内、且对侧仍按住的方向键补入，
/// 保持“两轴各一”的对角语义（旧版 desired_lurch_keys 的余韵补全）。
fn trail_fill(
    held: &mut Vec<i32>,
    physical: &[AtomicBool; 256],
    trail_until_ms: &[i64; 256],
    now_ms: i64,
) {
    for vk in WASD {
        if held.contains(&vk) {
            continue;
        }
        let until = trail_until_ms[vk as usize];
        if until == 0 || now_ms >= until {
            continue;
        }
        if physical[vk as usize].load(Ordering::Relaxed) {
            continue;
        }
        let opposite = opposite_wasd(vk);
        if opposite != 0 && held.contains(&opposite) {
            held.push(vk);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfg_direction_mapping_diagonals() {
        let mut keys = vec![0x57, 0x41]; // W+A
        map_cfg_direction_keys(&mut keys);
        assert_eq!(keys, vec![0x59]); // Y = 前左
        let mut keys = vec![0x53, 0x44]; // S+D
        map_cfg_direction_keys(&mut keys);
        assert_eq!(keys, vec![0x48]); // H = 后右
        let mut keys = vec![0x41]; // A
        map_cfg_direction_keys(&mut keys);
        assert_eq!(keys, vec![0x4B]); // K = 左
        let mut keys = vec![0x57]; // W
        map_cfg_direction_keys(&mut keys);
        assert_eq!(keys, vec![0x4F]); // O = 前
    }

    #[test]
    fn params_from_config_carries_values() {
        let cfg = Config::default();
        let params = params_from_config(&cfg);
        assert!(params.enabled);
        assert!(params.key_mode_cfg);
        assert_eq!(params.lurch_trigger, keys::key_name_to_vk("Space"));
        assert_eq!(params.lurch_start_delay_ms, 150);
    }
}
