//! SendInput 后端：通过 Win32 SendInput 直接发送鼠标事件。
//!
//! 适用场景：没有 kmBox 硬件（OUTPUT_BACKEND=sendinput）。语义与旧版
//! legacy/common/src/movement.cpp 中的 SendInputBackend 一致：
//! - move：MOUSEEVENTF_MOVE 相对位移；(0,0) 直接返回；
//! - set_left / click：LEFTDOWN / LEFTUP；click 为脱离线程
//!   “按下 → 保持 hold_ms → 释放”，不阻塞调用者；
//! - button_down：GetAsyncKeyState 读本机物理按键。

use std::mem::size_of;

use windows::Win32::UI::Input::KeyboardAndMouse::{
    MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
    KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, MAPVK_VK_TO_VSC, MOUSE_EVENT_FLAGS, MOUSEEVENTF_MOVE,
    MOUSEINPUT, VIRTUAL_KEY,
};

use super::{win32_key_down, Backend, BackendError};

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

impl Backend for SendInputBackend {
    fn move_delta(&self, dx: i32, dy: i32) -> Result<(), BackendError> {
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        send_mouse(MOUSEEVENTF_MOVE, dx, dy)
    }

    fn set_key(&self, vk: i32, down: bool) -> Result<(), BackendError> {
        // 与 StrafeHelper 一致：扫描码事件（游戏对注入扫描码兼容更好）。
        let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u32;
        let mut flags = KEYEVENTF_SCANCODE;
        if !down {
            flags |= KEYEVENTF_KEYUP;
        }
        let input = INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk as u16),
                    wScan: scan as u16,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        let sent = unsafe { SendInput(&[input], size_of::<INPUT>() as i32) };
        if sent != 1 {
            return Err(BackendError(format!("SendInput 键盘事件返回 {sent}")));
        }
        Ok(())
    }

    fn button_down(&self, button: &str) -> bool {
        win32_key_down(crate::keys::mouse_button_vk(button))
    }

    fn name(&self) -> &'static str {
        "SendInput"
    }
}
