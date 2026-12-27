#pragma once
// 异步抓屏供给（producer/consumer）：
//   capture 线程持续 AcquireNextFrame + GPU 裁切 + Map/回读；aim 线程只从邮箱取最新帧做
//   预处理/推理/瞄准。抓帧等待、回读与推理并行，避免每帧 "等新帧 + 推理" 串行把整循环 FPS 压低。
//   邮箱只保留最新帧：消费端来不及时覆盖旧帧（dropped 计数），不积压延迟；抓屏线程的 acquire
//   耗时与消费线程的等待都在状态里公开，便于 ai_timing.log/状态页区分。
#include "capture.hpp"
#include "types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace apex {

struct CaptureFeedState {
    bool apex_found = false;
    bool active = false;
    bool fallback = false;
    std::string mode = "未找到 Apex 窗口";
    std::string error;
    int width = 0;          // 实际抓取的检测区域宽（中心裁切后）
    int height = 0;         // 实际抓取的检测区域高
    int origin_x = 0;       // 检测区域相对客户区左上角的偏移
    int origin_y = 0;
    int client_width = 0;   // 完整客户区尺寸
    int client_height = 0;
    double acquire_ms = 0.0;       // capture 线程 acquire 耗时 EMA（含等新帧+回读；与消费并行）
    unsigned long long produced = 0;
    unsigned long long dropped = 0;
};

class CaptureFeed {
public:
    enum class Consume { Frame, Timeout, Stopped };

    CaptureFeed();
    ~CaptureFeed();
    CaptureFeed(const CaptureFeed&) = delete;
    CaptureFeed& operator=(const CaptureFeed&) = delete;

    // 启动抓屏线程（可重复调用；已在运行时无效）。
    void start();
    // 停止抓屏线程并释放抓屏资源（幂等；唤醒阻塞中的 consume）。
    void stop();

    // 吸附范围 FOV（px，clamp 到 [40,480]）：同时决定中心检测区域边长。
    // 线程安全，可在运行中随时更新；抓屏线程下一次 acquire 生效并在尺寸变化时重建 staging。
    void set_fov_radius(float fov_radius_px) noexcept;
    float fov_radius_px() const noexcept;

    // 取最新帧（Consumer）：最多等 timeout_ms。
    //   Frame   : out 已被换成最新帧（旧 out 缓冲回到邮箱复用）
    //   Timeout : 超时仍无新帧（无人窗口/最小化/抓屏失败等，状态见 state()）
    //   Stopped : 已停止
    Consume consume(Frame& out, unsigned timeout_ms);

    CaptureFeedState state() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace apex
