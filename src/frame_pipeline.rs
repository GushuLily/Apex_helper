//! 双缓冲最新帧槽（旧版 FramePipeline 的第一性原理移植）。
//!
//! 目的：让抓屏与推理重叠执行。抓屏线程持续把最新帧发布进共享槽
//! （缓冲区交换，零拷贝）；主线程每帧推理前取出最新帧。
//! - 世代号（generation）判断“有没有新帧”，避免重复推理同一帧；
//! - 没有新帧时 `take()` 返回 false——引擎对该帧只做后座补偿，
//!   保证按住开火时补偿不中断；
//! - 互斥锁保护共享槽；发布/取帧都很短（一次 memcpy），无锁竞争压力。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

struct Inner {
    shared: Vec<u8>,
    generation: u64,
}

pub struct FramePipeline {
    inner: Mutex<Inner>,
    // 主线程（run_loop）已消费的世代号。FramePipeline 经 Arc 跨线程共享
    // （抓屏线程 publish），因此必须是原子量而非 Cell。
    last_generation: AtomicU64,
}

impl FramePipeline {
    /// `bytes` = grab_size × grab_size × 4（BGRA）。
    pub fn new(bytes: usize) -> Self {
        FramePipeline {
            inner: Mutex::new(Inner {
                shared: vec![0u8; bytes],
                generation: 0,
            }),
            last_generation: AtomicU64::new(0),
        }
    }

    /// 抓屏线程：把刚抓到的帧与共享帧交换（零拷贝交接）。
    /// 交换后 `dst` 拿到旧共享帧，供下一轮抓屏复用（避免每帧分配）。
    pub fn publish(&self, dst: &mut Vec<u8>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if dst.len() == inner.shared.len() {
            std::mem::swap(&mut inner.shared, dst);
        } else {
            // 尺寸不一致（理论上不会发生）：退化为拷贝。
            inner.shared.clear();
            inner.shared.extend_from_slice(dst);
        }
        inner.generation = inner.generation.wrapping_add(1);
    }

    /// 主线程：有新帧则复制到 `out` 并返回 true；否则返回 false。
    pub fn take(&self, out: &mut Vec<u8>) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.generation == self.last_generation.load(Ordering::Relaxed) {
            return false;
        }
        out.clear();
        out.extend_from_slice(&inner.shared);
        self.last_generation.store(inner.generation, Ordering::Relaxed);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_returns_false_until_publish() {
        let pipeline = FramePipeline::new(8);
        let mut out = vec![0u8; 8];
        assert!(!pipeline.take(&mut out));
    }

    #[test]
    fn publish_then_take_yields_latest_frame() {
        let pipeline = FramePipeline::new(4);
        let mut capture_buf = vec![1u8, 2, 3, 4];
        pipeline.publish(&mut capture_buf);
        // 交换后 capture_buf 持有旧共享帧（全 0），可复用。
        assert_eq!(capture_buf, vec![0, 0, 0, 0]);

        let mut out = vec![0u8; 4];
        assert!(pipeline.take(&mut out));
        assert_eq!(out, vec![1, 2, 3, 4]);
        // 同一帧不重复取。
        assert!(!pipeline.take(&mut out));

        // 第二帧。
        capture_buf.extend_from_slice(&[9u8; 4]);
        capture_buf.truncate(4);
        capture_buf.copy_from_slice(&[5, 6, 7, 8]);
        pipeline.publish(&mut capture_buf);
        assert!(pipeline.take(&mut out));
        assert_eq!(out, vec![5, 6, 7, 8]);
    }
}
