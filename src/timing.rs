//! 共享计时工具：高精度等待与系统定时器分辨率。
//!
//! 第一性原理：实时控制循环的节拍精度由两个因素决定——
//! 1. 系统定时器分辨率（默认 ~15.6ms，会摧毁 1-2ms 级的移动 tick）；
//! 2. 等待策略（纯 sleep 有唤醒误差，纯自旋烧 CPU）。
//! 因此：进程启动时 timeBeginPeriod(1) 把分辨率提到 1ms，等待采用
//! 「sleep 到接近 deadline + 末段自旋」的混合策略（与旧版 timing.hpp 一致）。

use std::thread;
use std::time::{Duration, Instant};

/// 自旋等待到 deadline：先 sleep 到 deadline 前 ~0.7ms，再自旋/yield 收尾。
/// 用于 1ms 级精度的移动 tick 与帧节拍。
pub fn wait_until_precise(deadline: Instant) {
    const SPIN_MARGIN: Duration = Duration::from_micros(700);
    loop {
        let now = Instant::now();
        if deadline <= now {
            break;
        }
        let remaining = deadline - now;
        if remaining <= SPIN_MARGIN {
            break;
        }
        let sleep_for = remaining - SPIN_MARGIN;
        if sleep_for > Duration::from_millis(1) {
            thread::sleep(sleep_for - Duration::from_millis(1));
        } else {
            thread::yield_now();
        }
    }
    while Instant::now() < deadline {
        thread::yield_now();
    }
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(period: u32) -> u32;
    fn timeEndPeriod(period: u32) -> u32;
}

/// RAII：把系统定时器分辨率提到 1ms，drop 时恢复。
pub struct TimerResolution;

impl TimerResolution {
    pub fn new() -> Self {
        // 返回值是之前的分辨率；这里不需要恢复旧值（进程生命周期内固定 1ms）。
        unsafe {
            timeBeginPeriod(1);
        }
        TimerResolution
    }
}

impl Default for TimerResolution {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        unsafe {
            timeEndPeriod(1);
        }
    }
}