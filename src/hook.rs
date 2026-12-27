//! WH_KEYBOARD_LL 低级键盘钩子：记录物理按键的按下顺序（跳过注入事件）。
//!
//! 用途：身法辅助的 SOCD（后输入优先）需要知道同组相反方向键里最后按下的是
//! 哪一个；Lurch / 连跳需要知道触发键是否物理按住。钩子只读不拦截，运行在
//! 自带消息循环的独立线程里。

use std::ptr::addr_of_mut;
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, GetMessageW, SetWindowsHookExW, HOOKPROC, KBDLLHOOKSTRUCT, LLKHF_INJECTED,
    MSG, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP,
};

/// 按下顺序记录：插入顺序即按下顺序；`last_of` 取一组键里最后按下的。
#[derive(Default)]
pub struct PressLog {
    order: Vec<i32>,
}

impl PressLog {
    pub fn is_down(&self, vk: i32) -> bool {
        self.order.contains(&vk)
    }

    pub fn last_of(&self, group: &[i32]) -> Option<i32> {
        group
            .iter()
            .rev()
            .find(|vk| self.order.contains(vk))
            .copied()
    }

    fn press(&mut self, vk: i32) {
        if !self.order.contains(&vk) {
            self.order.push(vk);
        }
    }

    fn release(&mut self, vk: i32) {
        self.order.retain(|held| *held != vk);
    }
}

pub type PressLogArc = Arc<Mutex<PressLog>>;

// 钩子回调是静态函数；日志通过线程内 static mut 共享（只有一个钩子线程）。
static mut LOG: Option<PressLogArc> = None;

unsafe extern "system" fn hook_proc(ncode: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let result = CallNextHookEx(None, ncode, wparam, lparam);
    if ncode < 0 || (&*addr_of_mut!(LOG)).is_none() {
        return result;
    }
    let key = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
    if key.flags.0 & LLKHF_INJECTED.0 == 0 {
        let message = wparam.0 as u32;
        if message == WM_KEYDOWN || message == WM_SYSKEYDOWN {
            log_press(key.vkCode as i32);
        } else if message == WM_KEYUP || message == WM_SYSKEYUP {
            log_release(key.vkCode as i32);
        }
    }
    result
}

unsafe fn log_press(vk: i32) {
    if let Some(log) = (&mut *addr_of_mut!(LOG)).as_mut() {
        if let Ok(mut log) = log.lock() {
            log.press(vk);
        }
    }
}

unsafe fn log_release(vk: i32) {
    if let Some(log) = (&mut *addr_of_mut!(LOG)).as_mut() {
        if let Ok(mut log) = log.lock() {
            log.release(vk);
        }
    }
}

/// 启动钩子线程并返回共享的按下顺序记录。
pub fn start() -> PressLogArc {
    let log: PressLogArc = Arc::new(Mutex::new(PressLog::default()));
    let shared = Arc::clone(&log);
    std::thread::Builder::new()
        .name("kbd-hook".to_string())
        .spawn(move || unsafe {
            LOG = Some(shared);
            let proc: HOOKPROC = Some(hook_proc);
            let _ = SetWindowsHookExW(WH_KEYBOARD_LL, proc, None, 0);
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {}
        })
        .expect("钩子线程");
    log
}
