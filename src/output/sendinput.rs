//! SendInput 后端：通过 Win32 SendInput 直接发送鼠标事件。
//!
//! 适用场景：没有 kmBox 硬件（OUTPUT_BACKEND=sendinput）。语义与旧版
//! legacy/common/src/movement.cpp 中的 SendInputBackend 一致：
//! - move：MOUSEEVENTF_MOVE 相对位移；(0,0) 直接返回；
//! - set_left / click：LEFTDOWN / LEFTUP；click 为脱离线程
//!   “按下 → 保持 hold_ms → 释放”，不阻塞调用者；
//! - button_down：GetAsyncKeyState 读本机物理按键。

use std::mem::size_of;
use std::time::Duration;

use windows::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSE_EVENT_FLAGS, MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE, MOUSEINPUT,
};

use super::{win32_key_down, BackendError, MouseBackend};

pub struct SendInputBackend;

impl SendInputBackend {
    pub fn new() -> Self {
        SendInputBackend
    }
}

fn send_mouse(flags: MOUSE_EVENT_FLAGS, dx: i32, dy: i32) -> Result<(), BackendError> {
    let input = INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    let sent = unsafe { SendInput(&[input], size_of::<INPUT>() as i32) };
    if sent != 1 {
        let last_error = unsafe { windows::Win32::Foundation::GetLastError() };
        return Err(BackendError(format!(
            "SendInput 返回 {sent}（期望 1），GetLastError={}",
            last_error.0
        )));
    }
    Ok(())
}

impl MouseBackend for SendInputBackend {
    fn move_delta(&self, dx: i32, dy: i32) -> Result<(), BackendError> {
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        send_mouse(MOUSEEVENTF_MOVE, dx, dy)
    }

    fn set_left(&self, down: bool) -> Result<(), BackendError> {
        let flags = if down { MOUSEEVENTF_LEFTDOWN } else { MOUSEEVENTF_LEFTUP };
        send_mouse(flags, 0, 0)
    }

    fn click(&self, hold_ms: u32) {
        let hold = hold_ms.clamp(1, 500);
        // 脱离线程：按下 → 保持 → 释放（与旧版一致，不阻塞调用者）。
        let _ = std::thread::Builder::new()
            .name("sendinput-click".to_string())
            .spawn(move || {
                let _ = send_mouse(MOUSEEVENTF_LEFTDOWN, 0, 0);
                std::thread::sleep(Duration::from_millis(hold as u64));
                let _ = send_mouse(MOUSEEVENTF_LEFTUP, 0, 0);
            });
    }

    fn button_down(&self, button: &str) -> bool {
        win32_key_down(crate::keys::mouse_button_vk(button))
    }

    fn name(&self) -> &'static str {
        "SendInput"
    }
}