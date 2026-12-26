//! 移动控制器：把每帧的位移命令拆成 2ms tick 的细粒度鼠标步。
//!
//! 第一性原理：瞄准引擎每帧产生一个位移命令（最高 ~80Hz、单轴可达数百
//! 鼠标计数），但鼠标输出需要更细的粒度和即时取消能力，否则大位移一次性
//! 发出会产生“一顿一动”的手感和过冲。因此：
//! - `submit()` 放入待发送位移并递增序号（Condvar 唤醒移动线程）；
//! - 移动线程按 ≥min_step、≤100/轴 的步长拆分发送（~500 步/秒）；
//! - 序号保证“只执行最新命令”：新 submit 立即丢弃上一帧未发完的剩余，
//!   避免旧剩余叠加到新命令造成过冲与帧间振荡；
//! - `cancel()` 与 `submit(0,0)` 在移动线程视角完全等价（清空剩余、不
//!   发送），保留两个名字只为调用处可读性；
//! - Mutex + Condvar + 序号取消三件套缺一不可（旧版文档特别强调）。
//!
//! 失败传播：后端 move 出错时把错误存入 failure 槽并退出线程；主循环
//! 每帧 `take_failure()` 轮询并向上抛出（与旧版 rethrow_if_failed 一致）。

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::output::MouseBackend;

/// 移动 tick：2ms（旧版 kMoveTickMs）。kmNet 为 UDP 往返，每次调用约
/// 1ms（官方测速 ~900-1000 次/秒），2ms 一步留出余量。
const TICK: Duration = Duration::from_millis(2);
/// 单步上限（旧版 kStepLimit）。
const STEP_LIMIT: i32 = 100;
/// 单轴位移上限：kmBox 协议坐标为 signed short（旧版 kMaxMovePerAxis）。
const MAX_MOVE: f64 = 32767.0;

/// 旧版 clamp_move：相对位移限制在 short 范围内。
fn clamp_move(v: f64) -> f64 {
    v.clamp(-MAX_MOVE, MAX_MOVE)
}

#[derive(Default)]
struct Shared {
    pending_x: f64,
    pending_y: f64,
    sequence: u64,
    stopping: bool,
}

pub struct MovementController {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    last_x: Arc<AtomicI32>,
    last_y: Arc<AtomicI32>,
    failure: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
}

impl MovementController {
    /// `min_move_px`：每 tick 最小步长（夹紧 0..20，与旧版一致），避免
    /// 多数 tick 不动、偶尔攒成一大步的“一顿一动”。
    pub fn new(min_move_px: f64, backend: Arc<dyn MouseBackend>) -> Self {
        let min_step = min_move_px.clamp(0.0, 20.0);
        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let last_x = Arc::new(AtomicI32::new(0));
        let last_y = Arc::new(AtomicI32::new(0));
        let failure = Arc::new(Mutex::new(None));

        let thread = {
            let shared = Arc::clone(&shared);
            let last_x = Arc::clone(&last_x);
            let last_y = Arc::clone(&last_y);
            let failure = Arc::clone(&failure);
            std::thread::Builder::new()
                .name("movement".to_string())
                .spawn(move || run(shared, last_x, last_y, failure, backend, min_step))
                .expect("spawn movement thread")
        };

        MovementController {
            shared,
            last_x,
            last_y,
            failure,
            thread: Some(thread),
        }
    }

    /// 提交一个位移命令（鼠标计数）。夹紧 ±32767、递增序号、唤醒移动线程。
    pub fn submit(&self, dx: f64, dy: f64) {
        let (lock, cvar) = &*self.shared;
        let mut shared = lock.lock().unwrap_or_else(|e| e.into_inner());
        shared.pending_x = clamp_move(dx);
        shared.pending_y = clamp_move(dy);
        shared.sequence = shared.sequence.wrapping_add(1);
        drop(shared);
        cvar.notify_all();
    }

    /// 取消：清空未发完的位移、不发送（与旧版 cancel() 一致，包括把
    /// last_x/last_y 归零供状态显示）。
    pub fn cancel(&self) {
        let (lock, cvar) = &*self.shared;
        let mut shared = lock.lock().unwrap_or_else(|e| e.into_inner());
        shared.pending_x = 0.0;
        shared.pending_y = 0.0;
        shared.sequence = shared.sequence.wrapping_add(1);
        drop(shared);
        self.last_x.store(0, Ordering::Relaxed);
        self.last_y.store(0, Ordering::Relaxed);
        cvar.notify_all();
    }

    pub fn last_x(&self) -> i32 {
        self.last_x.load(Ordering::Relaxed)
    }

    pub fn last_y(&self) -> i32 {
        self.last_y.load(Ordering::Relaxed)
    }

    /// 主循环轮询：返回移动线程的第一个失败（如有）。
    pub fn take_failure(&self) -> Option<String> {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// 停止并 join 移动线程。
    pub fn stop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut shared = lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.stopping = true;
            shared.sequence = shared.sequence.wrapping_add(1);
            drop(shared);
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn run(
    shared: Arc<(Mutex<Shared>, Condvar)>,
    last_x: Arc<AtomicI32>,
    last_y: Arc<AtomicI32>,
    failure: Arc<Mutex<Option<String>>>,
    backend: Arc<dyn MouseBackend>,
    min_step: f64,
) {
    let (lock, cvar) = &*shared;
    let mut last_sequence: u64 = 0;
    // 本轮剩余位移：新命令到来时赋值，阶段二逐步发送。
    let mut remain_x: f64;
    let mut remain_y: f64;

    'outer: loop {
        // 阶段一：等待新命令（序号变化）。
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if guard.stopping {
                    return;
                }
                if guard.sequence != last_sequence {
                    break;
                }
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            last_sequence = guard.sequence;

            // 取消（或空位移）：本轮不移动，等待下一条命令。
            if guard.pending_x == 0.0 && guard.pending_y == 0.0 {
                continue 'outer;
            }

            // 新命令：只执行最新命令，丢弃上一帧未发完的位移。
            // 瞄准引擎每帧提交的是基于当前误差的完整位移，若把旧剩余
            // 位移叠加到新命令上会造成过冲、帧间来回振荡。
            remain_x = clamp_move(guard.pending_x);
            remain_y = clamp_move(guard.pending_y);
            guard.pending_x = 0.0;
            guard.pending_y = 0.0;
        }

        // 阶段二：每 tick 只发一个平滑小步（~500 次/秒）。
        loop {
            let want_x = remain_x;
            let want_y = remain_y;
            let want_len = want_x.hypot(want_y);

            // 单步目标：夹到 [min_step, 100]，确保每步至少移动 min_step；
            // 但剩余不足 min_step 时直接一次发完剩余（尾步）。
            let mut step_x = 0.0;
            let mut step_y = 0.0;
            if want_len > 0.5 {
                let step_len = if want_len < min_step {
                    want_len
                } else {
                    want_len.clamp(min_step, STEP_LIMIT as f64)
                };
                step_x = want_x / want_len * step_len;
                step_y = want_y / want_len * step_len;
            }

            // lround（四舍五入远离零）→ 夹紧 ±100/轴。
            let int_x = step_x.round() as i32;
            let int_y = step_y.round() as i32;
            let clamped_x = int_x.clamp(-STEP_LIMIT, STEP_LIMIT);
            let clamped_y = int_y.clamp(-STEP_LIMIT, STEP_LIMIT);

            if clamped_x != 0 || clamped_y != 0 {
                if let Err(error) = backend.move_delta(clamped_x, clamped_y) {
                    *failure.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(error.to_string());
                    return;
                }
                remain_x -= clamped_x as f64;
                remain_y -= clamped_y as f64;
                last_x.store(clamped_x, Ordering::Relaxed);
                last_y.store(clamped_y, Ordering::Relaxed);
            }

            // 移动耗尽则结束本轮。
            if remain_x.abs() < 0.5 && remain_y.abs() < 0.5 {
                break;
            }

            // 新命令到来则回到顶部以最新命令为准；否则等下一个 tick
            // 再发下一小步，保证移动均匀铺开。
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.sequence != last_sequence {
                drop(guard);
                continue 'outer;
            }
            let deadline = Instant::now() + TICK;
            loop {
                if guard.stopping || guard.sequence != last_sequence {
                    break;
                }
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (next_guard, wait_result) = cvar
                    .wait_timeout(guard, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
                if wait_result.timed_out() {
                    break;
                }
            }
            let stopping = guard.stopping;
            drop(guard);
            if stopping {
                return;
            }
        }
    }
}
