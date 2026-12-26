//! 窗口/光标门控：前台窗口关键字匹配 + 光标隐藏检测。
//!
//! 旧版语义（legacy/common/src/run_loop 的 gate）：
//! - gate = 前台窗口标题含关键字（不区分大小写；空 = 不限制）
//!   **且** 光标隐藏（GetCursorInfo 失败时视为隐藏，不阻塞——与旧版一致）。
//! - 前台窗口查询缓存 150ms：GetForegroundWindow + GetWindowTextW 不便宜，
//!   逐帧调用会拖慢循环；旧版同样做了缓存。
//! - 光标状态逐次实时查询（光标显隐变化必须立即反映到 gate）。

use std::mem::size_of;
use std::time::{Duration, Instant};

use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorInfo, GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW, CURSORINFO,
    CURSOR_SHOWING,
};

pub struct ForegroundGate {
    keyword: String,
    cache_until: Instant,
    cache_value: bool,
}

impl ForegroundGate {
    /// keyword：前台窗口标题关键字（不区分大小写）；空 = 不限制。
    pub fn new(keyword: &str) -> Self {
        ForegroundGate {
            keyword: keyword.to_lowercase(),
            cache_until: Instant::now(),
            cache_value: false,
        }
    }

    /// 前台窗口是否匹配关键字。结果缓存 150ms。
    pub fn foreground_matches(&mut self) -> bool {
        let now = Instant::now();
        if now < self.cache_until {
            return self.cache_value;
        }
        self.cache_value = self.query_foreground();
        self.cache_until = now + Duration::from_millis(150);
        self.cache_value
    }

    fn query_foreground(&self) -> bool {
        if self.keyword.is_empty() {
            return true;
        }
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.is_invalid() {
            return false;
        }
        let len = unsafe { GetWindowTextLengthW(hwnd) };
        if len <= 0 {
            return false;
        }
        let mut buf = vec![0u16; (len + 1) as usize];
        let copied = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if copied <= 0 {
            return false;
        }
        let title = String::from_utf16_lossy(&buf[..copied as usize]).to_lowercase();
        title.contains(&self.keyword)
    }

    /// 光标是否隐藏。GetCursorInfo 失败 → true（旧版语义：不阻塞主循环）。
    pub fn cursor_hidden() -> bool {
        let mut info = CURSORINFO::default();
        info.cbSize = size_of::<CURSORINFO>() as u32;
        match unsafe { GetCursorInfo(&mut info) } {
            Ok(()) => info.flags.0 & CURSOR_SHOWING.0 == 0,
            Err(_) => true,
        }
    }
}