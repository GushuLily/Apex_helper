#include "capture_feed.hpp"

#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <utility>

namespace apex {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// 没有进入 AcquireNextFrame 的失败（窗口最小化/无效、区域非法、GDI 失败等）短暂让出 CPU。
constexpr int kIdleSleepMs = 2;
// PrintWindow 回退没有垂直同步节流：保留约 100Hz 的软节流避免空耗 CPU（与显示节拍无关）。
constexpr int kFallbackThrottleMs = 8;

}  // namespace

struct CaptureFeed::Impl {
    enum class SlotState : std::uint8_t { Free, Ready, InUse };
    enum class PathKind : int { None = 0, Staging, ZeroCopy, Gdi };

    mutable std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool has_frame = false;
    Frame latest;               // CPU 路径：最新未消费帧
    CaptureFeedState st;
    unsigned long long dropped = 0;
    std::atomic<bool> running{false};
    std::atomic<float> fov_radius_px{200.0f};

    // 零拷贝 GPU 输出请求（aim 线程写，抓屏线程读）。
    std::atomic<int> desired_gpu_model{0};
    std::atomic<bool> desired_gpu_input_255{false};
    std::atomic<bool> gpu_output_on{false};

    // GPU 槽位邮箱（受 mu 保护；抓屏线程发布，aim 线程消费/归还）。
    std::array<SlotState, kMaxGpuSlots> slot_state{};
    int gpu_latest = -1;
    GpuFrame gpu_meta;
    std::uint64_t gpu_gen = 0;
    CaptureGpuHost host_info;
    GpuInputPool pool_info;

    // 最近发布帧的产出时刻（稳态时钟；复用帧龄 = now - held_at）。
    Clock::time_point gpu_captured_at{};
    Clock::time_point cpu_captured_at{};

    // ---- 无新帧复用旧帧（消费者持有上一帧；抓屏线程绝不覆盖） ----
    bool gpu_held = false;              // 已交付且仍由消费者持有的 GPU 槽位（InUse）
    int gpu_held_slot = -1;
    GpuFrame gpu_held_meta;
    Clock::time_point gpu_held_at{};
    std::uint64_t gpu_held_gen = 0;
    bool gpu_hold_cancel = false;       // 窗口消失：等下一次 consume_gpu 在安全点归还 held 槽
    bool cpu_held = false;              // 消费者 out 中仍是上一帧（CPU 路径，无需拷贝）
    Clock::time_point cpu_held_at{};
    unsigned long long reused = 0;
    double sum_reuse_age_ms = 0.0;

    // 抓屏线程本地。
    PathKind last_path = PathKind::None;
    bool ema_valid = false;
    Clock::time_point env_at{};

    bool stop_requested() {
        std::lock_guard<std::mutex> lk(mu);
        return stop;
    }

    // 可被 stop() 打断的等待；返回 true 表示收到停止请求。
    bool sleep_interruptible(int ms) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::milliseconds(ms), [this] { return stop; });
    }

    void set_state(bool apex_found, bool active, bool fallback, std::string mode, std::string error) {
        std::lock_guard<std::mutex> lk(mu);
        st.apex_found = apex_found;
        st.active = active;
        st.fallback = fallback;
        st.mode = std::move(mode);
        st.error = std::move(error);
    }

    // 归还消费者持有的 GPU 复用槽位。只能在安全点调用（消费者此刻不在推理该槽：consume 入口 /
    // 切换输出路径 / 停止 / 池重建）。调用方需持有 mu。
    void clear_gpu_hold_locked() {
        if (gpu_held && gpu_held_slot >= 0 && gpu_held_slot < kMaxGpuSlots &&
            gpu_held_gen == gpu_gen &&
            slot_state[static_cast<std::size_t>(gpu_held_slot)] == SlotState::InUse) {
            slot_state[static_cast<std::size_t>(gpu_held_slot)] = SlotState::Free;
        }
        gpu_held = false;
        gpu_held_slot = -1;
        gpu_held_meta = GpuFrame{};
        gpu_held_at = Clock::time_point{};
        gpu_held_gen = 0;
        gpu_hold_cancel = false;
    }

    // 抓屏窗口消失/会话失效：丢弃未消费的 Ready/CPU 帧并停用旧帧复用。GPU 的 InUse held 槽不能在这里
    // 直接释放（消费者可能正在推理它），只置 gpu_hold_cancel，由下一次 consume_gpu 在安全点归还。
    void invalidate_holds_locked() {
        if (gpu_held) gpu_hold_cancel = true;
        gpu_latest = -1;
        for (auto& s : slot_state) {
            if (s == SlotState::Ready) s = SlotState::Free;
        }
        has_frame = false;
        cpu_held = false;
        cpu_held_at = Clock::time_point{};
        cv.notify_all();
    }

    // 选可写 GPU 槽：优先 Free，其次非最新 Ready（陈旧帧），最后最新 Ready；绝不选 InUse（消费者持有/复用中）。
    int pick_gpu_slot_locked() const {
        for (int i = 0; i < kMaxGpuSlots; ++i) {
            if (slot_state[static_cast<std::size_t>(i)] == SlotState::Free) return i;
        }
        for (int i = 0; i < kMaxGpuSlots; ++i) {
            if (slot_state[static_cast<std::size_t>(i)] == SlotState::Ready && i != gpu_latest) {
                return i;
            }
        }
        if (gpu_latest >= 0 &&
            slot_state[static_cast<std::size_t>(gpu_latest)] == SlotState::Ready) {
            return gpu_latest;
        }
        return -1;
    }

    // 发布一帧 GPU 元数据（调用方持有 mu；slot 已从可写态标为 InUse）。计 produced/dropped 并更新邮箱。
    void publish_gpu_locked(int slot, int prev_latest, GpuFrame gf) {
        // 上一帧最新（尚未消费）被新帧替代 → 计 dropped；若已被消费/复用则 gpu_latest 为 -1。
        if (prev_latest >= 0 && gpu_latest == prev_latest &&
            slot_state[static_cast<std::size_t>(prev_latest)] == SlotState::Ready) {
            ++dropped;
        }
        slot_state[static_cast<std::size_t>(slot)] = SlotState::Ready;
        gpu_latest = slot;
        gpu_meta = gf;
        gpu_captured_at = Clock::now();
        st.width = gf.width;
        st.height = gf.height;
        st.origin_x = gf.origin_x;
        st.origin_y = gf.origin_y;
        st.client_width = gf.client_width;
        st.client_height = gf.client_height;
        ++st.produced;
        st.dropped = dropped;
        cv.notify_all();
    }

    // 发布一帧 CPU 像素（调用方持有 mu）。frame 与 latest 交换：frame 保留旧邮箱缓冲供抓屏线程复用。
    void publish_cpu_locked(Frame& frame) {
        if (has_frame) ++dropped;
        std::swap(latest, frame);
        has_frame = true;
        cpu_captured_at = Clock::now();
        st.width = latest.width;
        st.height = latest.height;
        st.origin_x = latest.origin_x;
        st.origin_y = latest.origin_y;
        st.client_width = latest.client_width;
        st.client_height = latest.client_height;
        ++st.produced;
        st.dropped = dropped;
        cv.notify_all();
    }

    // 把抓屏适配器/GPU 池/环境诊断同步到共享状态：池 generation 变化时清空 GPU 槽位邮箱。
    // 只在抓屏线程调用；poll_env 约 1 秒一次（枚举适配器，不每帧做）。
    void sync_gpu_info(Capture& capture, bool poll_env) {
        const CaptureGpuHost host = capture.gpu_host();
        const GpuInputPool pool = capture.gpu_pool();
        std::string env;
        const Clock::time_point now = Clock::now();
        if (poll_env && (env_at.time_since_epoch().count() == 0 ||
                         now - env_at >= std::chrono::milliseconds(1000))) {
            env = capture.environment();
            env_at = now;
        }
        std::lock_guard<std::mutex> lk(mu);
        host_info = host;
        const bool pool_changed =
            pool_info.ready != pool.ready || pool_info.generation != pool.generation ||
            pool_info.model_size != pool.model_size || pool_info.input_255 != pool.input_255 ||
            pool_info.adapter_luid != pool.adapter_luid ||
            pool_info.slot_count != pool.slot_count || pool_info.buffer_bytes != pool.buffer_bytes;
        if (pool_changed) {
            pool_info = pool;
            gpu_gen = pool.generation;
            clear_gpu_hold_locked();  // 旧池的复用槽位作废（新池句柄/缓冲已重建）
            slot_state.fill(SlotState::Free);
            gpu_latest = -1;
            cv.notify_all();
        }
        if (!env.empty() && env != st.env) st.env = std::move(env);
    }

    // 抓屏模式/回退变化同步到状态（init 之后以及每次 acquire 之后调用）。
    void sync_capture_state(Capture& capture) {
        const bool fb = capture.using_fallback();
        const bool dxgi = capture.mode() == Capture::Mode::DesktopDuplication;
        const std::string mode = fb ? "PrintWindow（回退）"
                                    : (dxgi ? "DXGI Desktop Duplication" : "未找到 Apex 窗口");
        const std::string error = fb ? capture.last_error() : std::string();
        std::lock_guard<std::mutex> lk(mu);
        if (st.fallback != fb || st.mode != mode || st.error != error || !st.active) {
            st.apex_found = capture.window() != nullptr;
            st.active = capture.initialized();
            st.fallback = fb;
            st.mode = mode;
            st.error = error;
        }
    }

    // 记录一帧的分段样本：路径切换时 EMA 重置为新样本（避免旧路径字段残留）；
    // 累计和供引擎按 1s 窗口取差。调用方需持有 mu，并已递增 produced。
    void record_sample_locked(PathKind path, double acquire, double frame_wait, double gpu_copy,
                              double map_wait, double memcpy_ms, double gpu_pre) {
        const bool reset = path != last_path || !ema_valid;
        auto blend = [reset](double& ema, double sample) {
            ema = reset ? sample : ema * 0.9 + sample * 0.1;
        };
        blend(st.acquire_ms, acquire);
        blend(st.frame_wait_ms, frame_wait);
        blend(st.gpu_copy_ms, gpu_copy);
        blend(st.map_wait_ms, map_wait);
        blend(st.memcpy_ms, memcpy_ms);
        blend(st.gpu_preprocess_ms, gpu_pre);
        last_path = path;
        ema_valid = true;
        st.zero_copy = path == PathKind::ZeroCopy;
        st.path = path == PathKind::ZeroCopy ? "zero-copy"
                  : path == PathKind::Gdi    ? "gdi"
                                             : "staging";
        st.sum_acquire_ms += acquire;
        st.sum_frame_wait_ms += frame_wait;
        st.sum_gpu_copy_ms += gpu_copy;
        st.sum_map_wait_ms += map_wait;
        st.sum_memcpy_ms += memcpy_ms;
        st.sum_gpu_preprocess_ms += gpu_pre;
    }

    void worker_main() {
        Capture capture;
        Frame work;
        bool waiting = false;
        Clock::time_point wait_start{};
        auto reset_wait = [&waiting]() { waiting = false; };

        for (;;) {
            if (stop_requested()) break;
            capture.set_fov_radius(fov_radius_px.load(std::memory_order_relaxed));

            if (!capture.initialized()) {
                const HWND hwnd = find_apex_window();
                if (hwnd == nullptr) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        invalidate_holds_locked();
                    }
                    set_state(false, false, false, "未找到 Apex 窗口", "");
                    reset_wait();
                    if (sleep_interruptible(50)) break;
                    continue;
                }
                if (!capture.init(hwnd, kDefaultAcquireTimeoutMs)) {
                    const std::string err = capture.last_error();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        invalidate_holds_locked();
                    }
                    set_state(true, false, false, "连接失败", err);
                    reset_wait();
                    if (sleep_interruptible(100)) break;
                    continue;
                }
                const bool fallback = capture.using_fallback();
                set_state(true, true, fallback,
                          fallback ? "PrintWindow（回退）" : "DXGI Desktop Duplication",
                          fallback ? capture.last_error() : "");
                env_at = Clock::time_point{};
                sync_gpu_info(capture, false);
            }

            // 按 aim 线程的模型规格构建/重建零拷贝预处理池；未启用时释放池。
            const int want_model = desired_gpu_model.load(std::memory_order_relaxed);
            if (want_model > 0) {
                capture.prepare_gpu_input(want_model,
                                          desired_gpu_input_255.load(std::memory_order_relaxed));
            } else if (capture.gpu_pool().ready) {
                capture.prepare_gpu_input(0, false);
            }
            sync_gpu_info(capture, true);
            sync_capture_state(capture);

            const bool gpu_mode =
                gpu_output_on.load(std::memory_order_relaxed) &&
                capture.mode() == Capture::Mode::DesktopDuplication && capture.gpu_pool().ready;

            // ---------------------------------------------------------- 零拷贝 GPU 路径
            if (gpu_mode) {
                int slot = -1;
                int prev_latest = -1;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    slot = pick_gpu_slot_locked();
                    if (slot < 0) {
                        // 所有槽位都在推理手中：等释放（推理一帧完成后 release_gpu）。
                        cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                            if (stop) return true;
                            for (int i = 0; i < kMaxGpuSlots; ++i) {
                                if (slot_state[static_cast<std::size_t>(i)] != SlotState::InUse) {
                                    return true;
                                }
                            }
                            return false;
                        });
                        slot = pick_gpu_slot_locked();
                    }
                    if (slot >= 0) {
                        prev_latest = gpu_latest;
                        slot_state[static_cast<std::size_t>(slot)] = SlotState::InUse;
                    }
                }
                if (slot < 0) continue;  // 等推理归还槽位，不进入等帧计时

                if (!waiting) {
                    wait_start = Clock::now();
                    waiting = true;
                }
                GpuFrame gf{};
                const bool got = capture.acquire_gpu(slot, gf);
                const CaptureTimings t = capture.last_timings();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    st.attempts += t.attempts;
                    st.timeouts += t.timeouts;
                    st.cursor_only += t.cursor_only;
                }
                sync_gpu_info(capture, false);
                sync_capture_state(capture);
                const double acquire = elapsed_ms(wait_start, Clock::now());

                if (!got) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_state[static_cast<std::size_t>(slot)] = SlotState::Free;
                        cv.notify_all();
                    }
                    if (t.attempts == 0 || !capture.gpu_pool().ready) {
                        // 未进入等帧等待（窗口最小化/区域非法/池失效）：短暂让出 CPU 后重试。
                        reset_wait();
                        if (sleep_interruptible(kIdleSleepMs)) break;
                    }
                    // 超时/仅光标：AcquireNextFrame 已等待，直接重试，不额外 sleep。
                    continue;
                }

                const double busy = t.gpu_copy_ms + t.map_wait_ms + t.memcpy_ms + t.gpu_preprocess_ms;
                const double frame_wait = std::max(0.0, acquire - busy);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    publish_gpu_locked(slot, prev_latest, gf);
                    record_sample_locked(PathKind::ZeroCopy, acquire, frame_wait, t.gpu_copy_ms,
                                         t.map_wait_ms, t.memcpy_ms, t.gpu_preprocess_ms);
                }
                waiting = false;
                continue;
            }

            // ---------------------------------------------------------- CPU 路径（staging / GDI）
            if (!waiting) {
                wait_start = Clock::now();
                waiting = true;
            }
            const bool got = capture.acquire(work);
            const CaptureTimings t = capture.last_timings();
            {
                std::lock_guard<std::mutex> lk(mu);
                st.attempts += t.attempts;
                st.timeouts += t.timeouts;
                st.cursor_only += t.cursor_only;
            }
            sync_gpu_info(capture, false);
            sync_capture_state(capture);
            const double acquire = elapsed_ms(wait_start, Clock::now());
            if (!got) {
                // 窗口被关闭/销毁：结束当前抓屏会话，下一轮重新查找窗口。
                if (!IsWindow(capture.window())) {
                    capture.shutdown();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        invalidate_holds_locked();
                    }
                    set_state(false, false, false, "未找到 Apex 窗口", "");
                    reset_wait();
                    sync_gpu_info(capture, true);
                    if (sleep_interruptible(50)) break;
                    continue;
                }
                if (t.attempts == 0) {
                    // 没有进入 AcquireNextFrame 等待（最小化/区域非法/GDI 失败等）。
                    reset_wait();
                    if (sleep_interruptible(kIdleSleepMs)) break;
                }
                continue;
            }

            const bool fallback = capture.using_fallback();
            const double busy = t.gpu_copy_ms + t.map_wait_ms + t.memcpy_ms + t.gpu_preprocess_ms;
            const double frame_wait = std::max(0.0, acquire - busy);
            {
                std::lock_guard<std::mutex> lk(mu);
                publish_cpu_locked(work);
                record_sample_locked(fallback ? PathKind::Gdi : PathKind::Staging, acquire,
                                     frame_wait, t.gpu_copy_ms, t.map_wait_ms, t.memcpy_ms,
                                     t.gpu_preprocess_ms);
            }
            waiting = false;
            // PrintWindow 回退无垂直同步节流：保留软节流避免空耗 CPU（与显示节拍无关）。
            if (fallback) {
                if (sleep_interruptible(kFallbackThrottleMs)) break;
            }
        }
        capture.shutdown();
    }
};

CaptureFeed::CaptureFeed() : impl_(std::make_unique<Impl>()) {}
CaptureFeed::~CaptureFeed() { stop(); }

void CaptureFeed::start() {
    Impl& d = *impl_;
    {
        std::lock_guard<std::mutex> lk(d.mu);
        if (d.running.load(std::memory_order_acquire)) return;
        d.stop = false;
        d.has_frame = false;
        d.latest = Frame{};
        d.st = CaptureFeedState{};
        d.dropped = 0;
        d.slot_state.fill(Impl::SlotState::Free);
        d.gpu_latest = -1;
        d.gpu_meta = GpuFrame{};
        d.gpu_gen = 0;
        d.gpu_captured_at = Clock::time_point{};
        d.cpu_captured_at = Clock::time_point{};
        d.gpu_held = false;
        d.gpu_held_slot = -1;
        d.gpu_held_meta = GpuFrame{};
        d.gpu_held_at = Clock::time_point{};
        d.gpu_held_gen = 0;
        d.gpu_hold_cancel = false;
        d.cpu_held = false;
        d.cpu_held_at = Clock::time_point{};
        d.reused = 0;
        d.sum_reuse_age_ms = 0.0;
        d.host_info = CaptureGpuHost{};
        d.pool_info = GpuInputPool{};
        d.last_path = Impl::PathKind::None;
        d.ema_valid = false;
        d.running.store(true, std::memory_order_release);
    }
    try {
        d.worker = std::thread([&d] { d.worker_main(); });
    } catch (...) {
        std::lock_guard<std::mutex> lk(d.mu);
        d.running.store(false, std::memory_order_release);
        d.stop = true;
    }
}

void CaptureFeed::stop() {
    Impl& d = *impl_;
    {
        std::lock_guard<std::mutex> lk(d.mu);
        d.stop = true;
        d.cv.notify_all();
    }
    if (d.worker.joinable()) d.worker.join();
    {
        std::lock_guard<std::mutex> lk(d.mu);
        d.has_frame = false;
        d.latest = Frame{};
        d.slot_state.fill(Impl::SlotState::Free);
        d.gpu_latest = -1;
        d.gpu_held = false;
        d.gpu_held_slot = -1;
        d.gpu_held_meta = GpuFrame{};
        d.gpu_held_at = Clock::time_point{};
        d.gpu_held_gen = 0;
        d.gpu_hold_cancel = false;
        d.cpu_held = false;
        d.cpu_held_at = Clock::time_point{};
        d.running.store(false, std::memory_order_release);
    }
}

void CaptureFeed::set_fov_radius(float fov_radius_px) noexcept {
    if (!std::isfinite(fov_radius_px) || fov_radius_px <= 0.0f) fov_radius_px = 200.0f;
    fov_radius_px = std::clamp(fov_radius_px, static_cast<float>(apex::kAimFovMinPx),
                               static_cast<float>(apex::kAimFovMaxPx));
    impl_->fov_radius_px.store(fov_radius_px, std::memory_order_relaxed);
}

float CaptureFeed::fov_radius_px() const noexcept {
    return impl_->fov_radius_px.load(std::memory_order_relaxed);
}

CaptureFeed::Consume CaptureFeed::consume(Frame& out, unsigned timeout_ms, bool* reused,
                                          double* frame_age_ms) {
    Impl& d = *impl_;
    std::unique_lock<std::mutex> lk(d.mu);
    auto take_new = [&]() {
        std::swap(out, d.latest);
        d.has_frame = false;
        d.cpu_held = true;
        d.cpu_held_at = d.cpu_captured_at;
        if (reused != nullptr) *reused = false;
        if (frame_age_ms != nullptr) *frame_age_ms = 0.0;
        return Consume::Frame;
    };
    if (d.stop) return Consume::Stopped;
    if (d.has_frame) return take_new();
    if (d.cpu_held) {
        // 无新帧：直接复用上一帧（out 保持原样，不阻塞）。produced/dropped 不变，复用单独累计。
        const double age = elapsed_ms(d.cpu_held_at, Clock::now());
        ++d.reused;
        d.sum_reuse_age_ms += age;
        d.st.reused = d.reused;
        d.st.sum_reuse_age_ms = d.sum_reuse_age_ms;
        d.st.reuse_age_ms = age;
        if (reused != nullptr) *reused = true;
        if (frame_age_ms != nullptr) *frame_age_ms = age;
        return Consume::Frame;
    }
    d.cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                  [&d] { return d.stop || d.has_frame; });
    if (d.stop) return Consume::Stopped;
    if (!d.has_frame) return Consume::Timeout;
    return take_new();
}

void CaptureFeed::configure_gpu_input(int model_size, bool input_255) {
    Impl& d = *impl_;
    if (model_size <= 0) {
        d.desired_gpu_model.store(0, std::memory_order_relaxed);
        d.desired_gpu_input_255.store(false, std::memory_order_relaxed);
        return;
    }
    d.desired_gpu_input_255.store(input_255, std::memory_order_relaxed);
    d.desired_gpu_model.store(model_size, std::memory_order_relaxed);
}

void CaptureFeed::enable_gpu_output(bool on) {
    Impl& d = *impl_;
    {
        std::lock_guard<std::mutex> lk(d.mu);
        const bool changed = d.gpu_output_on.load(std::memory_order_relaxed) != on;
        d.gpu_output_on.store(on, std::memory_order_relaxed);
        if (changed) {
            // 切换路径时清理两条邮箱中的存量帧与复用状态，避免消费到切换前的陈旧帧。
            // 切换发生在 aim 线程两帧之间（或推理失败回退时），此刻消费者不在推理复用槽位，可安全归还。
            d.clear_gpu_hold_locked();
            d.gpu_latest = -1;
            for (auto& s : d.slot_state) {
                if (s == Impl::SlotState::Ready) s = Impl::SlotState::Free;
            }
            d.cpu_held = false;
            d.cpu_held_at = Clock::time_point{};
            if (on) {
                // 切到 GPU 路径：CPU 邮箱里的旧帧不再有效。
                d.has_frame = false;
                d.latest = Frame{};
            }
            d.cv.notify_all();
        }
    }
}

CaptureGpuHost CaptureFeed::gpu_host() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->host_info;
}

GpuInputPool CaptureFeed::gpu_output() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->pool_info;
}

CaptureFeed::Consume CaptureFeed::consume_gpu(GpuFrame& out, unsigned timeout_ms, bool* reused,
                                              double* frame_age_ms) {
    Impl& d = *impl_;
    std::unique_lock<std::mutex> lk(d.mu);
    if (d.stop) return Consume::Stopped;
    bool cancel_now = false;
    if (d.gpu_hold_cancel) {
        // 窗口消失后第一次消费：在安全点归还 held 槽；本轮不返回旧帧，让引擎走无帧重置路径。
        d.clear_gpu_hold_locked();
        cancel_now = true;
    }
    auto take_new = [&]() -> bool {
        const int slot = d.gpu_latest;
        if (slot < 0 || slot >= kMaxGpuSlots ||
            d.slot_state[static_cast<std::size_t>(slot)] != Impl::SlotState::Ready) {
            return false;
        }
        if (d.gpu_held) {
            // 新帧接管：归还上一次复用的 InUse 槽位，抓屏线程可立即复用。
            if (d.gpu_held_slot >= 0 && d.gpu_held_slot < kMaxGpuSlots &&
                d.gpu_held_gen == d.gpu_gen &&
                d.slot_state[static_cast<std::size_t>(d.gpu_held_slot)] == Impl::SlotState::InUse) {
                d.slot_state[static_cast<std::size_t>(d.gpu_held_slot)] = Impl::SlotState::Free;
            }
            d.gpu_held = false;
            d.gpu_held_slot = -1;
            d.gpu_held_meta = GpuFrame{};
            d.gpu_held_at = Clock::time_point{};
            d.gpu_held_gen = 0;
        }
        d.slot_state[static_cast<std::size_t>(slot)] = Impl::SlotState::InUse;
        d.gpu_latest = -1;
        d.gpu_held = true;
        d.gpu_held_slot = slot;
        d.gpu_held_meta = d.gpu_meta;
        d.gpu_held_at = d.gpu_captured_at;
        d.gpu_held_gen = d.gpu_gen;
        out = d.gpu_held_meta;
        if (reused != nullptr) *reused = false;
        if (frame_age_ms != nullptr) *frame_age_ms = 0.0;
        d.cv.notify_all();
        return true;
    };
    if (d.gpu_latest < 0 && !d.gpu_held && !cancel_now) {
        d.cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                      [&d] { return d.stop || d.gpu_latest >= 0; });
        if (d.stop) return Consume::Stopped;
    }
    if (d.gpu_latest >= 0 && take_new()) return Consume::Frame;
    if (cancel_now) return Consume::Timeout;
    if (d.gpu_held && d.gpu_held_gen == d.gpu_gen && d.gpu_held_slot >= 0 &&
        d.gpu_held_slot < kMaxGpuSlots &&
        d.slot_state[static_cast<std::size_t>(d.gpu_held_slot)] == Impl::SlotState::InUse) {
        // 无新帧：立即复用上次消费的槽位（保持 InUse，抓屏线程不会覆盖），不阻塞等待。
        const double age = elapsed_ms(d.gpu_held_at, Clock::now());
        ++d.reused;
        d.sum_reuse_age_ms += age;
        d.st.reused = d.reused;
        d.st.sum_reuse_age_ms = d.sum_reuse_age_ms;
        d.st.reuse_age_ms = age;
        out = d.gpu_held_meta;
        if (reused != nullptr) *reused = true;
        if (frame_age_ms != nullptr) *frame_age_ms = age;
        return Consume::Frame;
    }
    return Consume::Timeout;
}

void CaptureFeed::release_gpu(int slot, std::uint64_t generation) {
    Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.mu);
    if (slot < 0 || slot >= kMaxGpuSlots || generation != d.gpu_gen) return;
    if (d.slot_state[static_cast<std::size_t>(slot)] == Impl::SlotState::InUse) {
        d.slot_state[static_cast<std::size_t>(slot)] = Impl::SlotState::Free;
        if (d.gpu_held && d.gpu_held_slot == slot) {
            d.gpu_held = false;
            d.gpu_held_slot = -1;
            d.gpu_held_meta = GpuFrame{};
            d.gpu_held_at = Clock::time_point{};
            d.gpu_held_gen = 0;
        }
        d.cv.notify_all();
    }
}

CaptureFeedState CaptureFeed::state() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}

int CaptureFeed::inject_gpu_frame(const GpuFrame& frame) {
    Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.mu);
    if (d.stop) return -1;
    const int prev_latest = d.gpu_latest;
    const int slot = d.pick_gpu_slot_locked();
    if (slot < 0) return -1;
    d.slot_state[static_cast<std::size_t>(slot)] = Impl::SlotState::InUse;
    GpuFrame gf = frame;
    gf.slot = slot;
    gf.generation = d.gpu_gen;
    d.publish_gpu_locked(slot, prev_latest, gf);
    return slot;
}

void CaptureFeed::inject_cpu_frame(Frame frame) {
    Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.mu);
    if (d.stop) return;
    d.publish_cpu_locked(frame);
}

}  // namespace apex
