//! 输入输出后端抽象与工厂（鼠标位移 + 键盘按键共用同一后端选择）。
//!
//! 两种后端（OUTPUT_BACKEND）：
//! - `sendinput`：Win32 SendInput 直接发鼠标/键盘事件（无 kmBox 硬件时用）；
//! - `kmnet`：kmBoxNet UDP 协议（官方 C++ SDK 的第一性原理重实现），
//!   并启用物理键鼠监控（monitor）。
//!
//! 后端接口刻意最小化（位移/按键/按键读取），引擎只依赖 trait。

pub mod kmnet;
pub mod sendinput;

use std::sync::Arc;

use crate::config::Config;

/// 后端错误。消息面向终端用户（中文），携带上下文。
#[derive(Debug)]
pub struct BackendError(pub String);

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for BackendError {}

impl From<std::io::Error> for BackendError {
    fn from(error: std::io::Error) -> Self {
        BackendError(error.to_string())
    }
}

pub trait Backend: Send + Sync {
    /// 相对位移（鼠标计数）。
    fn move_delta(&self, dx: i32, dy: i32) -> Result<(), BackendError>;
    /// 键盘按键按下/释放（VK 码；sendinput 用扫描码，kmnet 用键盘状态包）。
    fn set_key(&self, vk: i32, down: bool) -> Result<(), BackendError>;
    /// 按键/鼠标按钮当前是否按下（按钮名见 keys 模块）。
    fn button_down(&self, button: &str) -> bool;
    /// 后端名称（状态行显示）。
    fn name(&self) -> &'static str;
}

/// Win32 物理按键状态（GetAsyncKeyState 的 0x8000 位 = 当前按下）。
#[cfg(windows)]
pub(crate) fn win32_key_down(vk: i32) -> bool {
    if vk == 0 {
        return false;
    }
    let state = unsafe {
        windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(vk)
    };
    (state as u16) & 0x8000 != 0
}

/// 按配置创建后端。
pub fn make_backend(cfg: &Config) -> Result<Arc<dyn Backend>, BackendError> {
    match cfg.output_backend.as_str() {
        "sendinput" => Ok(Arc::new(sendinput::SendInputBackend::new())),
        "kmnet" => Ok(kmnet::KmNetBackend::connect(cfg, true)?),
        other => Err(BackendError(format!(
            "OUTPUT_BACKEND 必须为 sendinput/kmnet，得到 {other:?}"
        ))),
    }
}
