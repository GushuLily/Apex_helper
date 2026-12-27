#include "capture_feed.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace apex {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

struct CaptureFeed::Impl {
    mutable std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool has_frame = false;
    Frame latest;               // 邮箱：最新未消费帧
    CaptureFeedState st;
    unsigned long long dropped = 0;
    std::atomic<bool> running{false};
    std::atomic<float> fov_radius_px{200.0f};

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

    void worker_main() {
        Capture capture;
        Frame work;
        for (;;) {
            if (stop_requested()) break;
            capture.set_fov_radius(fov_radius_px.load(std::memory_order_relaxed));

            if (!capture.initialized()) {
                const HWND hwnd = find_apex_window();
                if (hwnd == nullptr) {
                    set_state(false, false, false, "未找到 Apex 窗口", "");
                    if (sleep_interruptible(250)) break;
                    continue;
                }
                if (!capture.init(hwnd, 16)) {
                    const std::string err = capture.last_error();
                    set_state(true, false, false, "连接失败", err);
                    if (sleep_interruptible(500)) break;
                    continue;
                }
                const bool fallback = capture.using_fallback();
                set_state(true, true, fallback,
                          fallback ? "PrintWindow（回退）" : "DXGI Desktop Duplication",
                          fallback ? capture.last_error() : "");
            }

            const Clock::time_point t0 = Clock::now();
            const bool got = capture.acquire(work);  // 阻塞等新帧 + GPU 裁切 + Map 回读
            const double acquire_ms = elapsed_ms(t0, Clock::now());

            if (!got) {
                // 窗口被关闭/销毁：结束当前抓屏会话，下一轮重新查找窗口。
                if (!IsWindow(capture.window())) {
                    capture.shutdown();
                    set_state(false, false, false, "未找到 Apex 窗口", "");
                    if (sleep_interruptible(250)) break;
                    continue;
                }
                // 没有新帧/仅光标更新/最小化/抓屏暂时失败：短暂让出 CPU 后重试（与旧同步实现一致）。
                {
                    std::lock_guard<std::mutex> lk(mu);
                    st.acquire_ms = st.acquire_ms <= 0.0
                                        ? acquire_ms
                                        : st.acquire_ms * 0.9 + acquire_ms * 0.1;
                }
                if (sleep_interruptible(1)) break;
                continue;
            }

            // 发布最新帧到邮箱（单槽覆盖）；work 收回旧邮箱缓冲用于下一次采集，避免每帧分配。
            {
                std::lock_guard<std::mutex> lk(mu);
                if (has_frame) ++dropped;
                std::swap(latest, work);
                has_frame = true;
                st.width = latest.width;
                st.height = latest.height;
                st.origin_x = latest.origin_x;
                st.origin_y = latest.origin_y;
                st.client_width = latest.client_width;
                st.client_height = latest.client_height;
                st.acquire_ms = st.acquire_ms <= 0.0 ? acquire_ms
                                                      : st.acquire_ms * 0.9 + acquire_ms * 0.1;
                ++st.produced;
                st.dropped = dropped;
                cv.notify_all();
            }
            // PrintWindow 回退无垂直同步节流：与旧同步路径一样降速到约 100Hz 以免空耗 CPU。
            if (capture.using_fallback()) {
                if (sleep_interruptible(8)) break;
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

CaptureFeed::Consume CaptureFeed::consume(Frame& out, unsigned timeout_ms) {
    Impl& d = *impl_;
    std::unique_lock<std::mutex> lk(d.mu);
    d.cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                  [&d] { return d.stop || d.has_frame; });
    if (d.stop) return Consume::Stopped;
    if (!d.has_frame) return Consume::Timeout;
    std::swap(out, d.latest);
    d.has_frame = false;
    return Consume::Frame;
}

CaptureFeedState CaptureFeed::state() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}

}  // namespace apex
