#pragma once
// 异步抓屏供给（producer/consumer）：
//   capture 线程持续抓屏；aim 线程只取最新帧做推理/瞄准。
//   - CPU 路径（staging 回退/PrintWindow）：Frame 像素走最新帧邮箱；抓帧等待/回读与推理并行。
//   - 零拷贝 GPU 路径：抓屏线程在 D3D11 设备上用 compute 把桌面纹理预处理到共享缓冲槽位，
//     推理侧（D3D12/DML，同适配器）直接绑定该缓冲作为模型输入；邮箱只传递槽位索引与元数据。
//     槽位三态（Free/Ready/InUse）：抓屏覆盖陈旧 Ready 帧（dropped 计数），InUse 槽位等待归还。
//   两种路径的耗时都分段公开，供 ai_timing.log / 状态页区分（frame_wait/gpu_copy/map_wait/
//   memcpy/gpu_preprocess）。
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
    std::string path;               // 抓屏路径："zero-copy" | "staging" | "gdi" | "-"
    int width = 0;                  // 实际抓取的检测区域宽（中心裁切后）
    int height = 0;                 // 实际抓取的检测区域高
    int origin_x = 0;               // 检测区域相对客户区左上角的偏移
    int origin_y = 0;
    int client_width = 0;           // 完整客户区尺寸
    int client_height = 0;
    bool zero_copy = false;         // 当前是否零拷贝 GPU 输出
    // 最近交付帧的分段 EMA（ms；与推理并行）。零拷贝路径 gpu_copy/map_wait/memcpy 恒为 0，
    // gpu_preprocess 是抓屏线程 D3D11 compute 提交+等待完成的耗时。
    double acquire_ms = 0.0;        // 完整一帧：frame_wait + gpu_copy + map_wait + memcpy + gpu_preprocess
    double frame_wait_ms = 0.0;     // 等新帧（AcquireNextFrame；含无新帧重试与重试间隙）
    double gpu_copy_ms = 0.0;       // CopySubresourceRegion 提交（staging 路径）
    double map_wait_ms = 0.0;       // Map 等待 GPU 完成（staging 路径）
    double memcpy_ms = 0.0;         // staging → Frame CPU 拷贝（staging 路径）
    double gpu_preprocess_ms = 0.0; // 零拷贝 GPU 预处理（compute 提交 + 完成等待）
    // 累计值：引擎按 ~1s 窗口取差，得到日志里的 1s 平均/次数。
    unsigned long long produced = 0;
    unsigned long long dropped = 0;
    // ---- 无新帧复用旧帧（复用帧不计入 produced/dropped，单独统计） ----
    unsigned long long reused = 0;      // 累计复用旧帧次数（无新帧时返回上一帧）
    double sum_reuse_age_ms = 0.0;      // 累计复用帧龄（ms，自该帧被抓屏线程产出起算；窗口平均用）
    double reuse_age_ms = 0.0;          // 最近一次复用帧的帧龄（ms）
    unsigned long long attempts = 0;     // AcquireNextFrame 调用次数
    unsigned long long timeouts = 0;     // 超时无新帧次数
    unsigned long long cursor_only = 0;  // 仅光标更新次数
    double sum_acquire_ms = 0.0;
    double sum_frame_wait_ms = 0.0;
    double sum_gpu_copy_ms = 0.0;
    double sum_map_wait_ms = 0.0;
    double sum_memcpy_ms = 0.0;
    double sum_gpu_preprocess_ms = 0.0;
    std::string env;                // 环境诊断（启动/变化时写入 ai_timing.log 与状态页）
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
    // 停止抓屏线程并释放抓屏资源（幂等；唤醒阻塞中的 consume/consume_gpu）。
    void stop();

    // 吸附范围 FOV（px，clamp 到 [40,480]）：同时决定中心检测区域边长。
    // 线程安全，可在运行中随时更新；抓屏线程下一次 acquire 生效并在尺寸变化时重建。
    void set_fov_radius(float fov_radius_px) noexcept;
    float fov_radius_px() const noexcept;

    // 取最新 CPU 帧（Consumer；staging/PrintWindow 路径）：
    //   Frame   : 有新帧时 out 被换成最新帧（旧 out 缓冲回到邮箱复用）；无新帧时直接复用上一帧
    //             —— 立即返回 Frame（不等待 timeout_ms），out 保持不变，*reused=true、*frame_age_ms=帧龄。
    //   Timeout : 尚无任何可复用帧且超时仍无新帧（无人窗口/最小化/抓屏失败等，状态见 state()）
    //   Stopped : 已停止
    // 复用约定：调用方须用同一个 out 对象持续消费（首次成功后 out 中始终是最近一帧）；复用帧不改变
    // produced/dropped，只在 state().reused / sum_reuse_age_ms 累计。enable_gpu_output 切换或 stop()
    // 会清除 CPU 复用帧。
    Consume consume(Frame& out, unsigned timeout_ms, bool* reused = nullptr,
                    double* frame_age_ms = nullptr);

    // ---- 零拷贝 GPU 输入（线程安全；由 aim 线程编排） ----
    // 期望的模型输入规格（model_size² 的 float32 NCHW；input_255 控制归一化）。
    // 抓屏线程据此在 D3D11 设备上构建/重建共享缓冲池；<=0 关闭并释放。
    void configure_gpu_input(int model_size, bool input_255);
    // 是否让抓屏线程产出零拷贝 GPU 帧（需先在推理侧成功绑定 gpu_output() 的句柄）。
    void enable_gpu_output(bool on);
    // 抓屏 DXGI 设备所在适配器（宿主信息；dxgi_ready=false 表示当前不是 DXGI 路径）。
    CaptureGpuHost gpu_host() const;
    // 当前 GPU 预处理池（ready=true 时 handles 有效；generation 变化需重新绑定）。
    GpuInputPool gpu_output() const;

    // 取最新 GPU 帧槽位：
    //   - 有新 Ready 帧：标记为 InUse 并返回元数据（复用中的旧槽位同时归还 Free），reused=false；
    //   - 无新帧但已持有上次消费的槽位：立即返回同一槽位（保持 InUse），reused=true、*frame_age_ms=帧龄；
    //     槽位在复用/推理期间保持 InUse，抓屏线程只会写 Free/Ready 槽，不会破坏正在复用/推理的帧；
    //   - 无新帧且尚未持有槽位：等 timeout_ms 后 Timeout。
    // 调用方无需每帧 release_gpu：下一次 consume_gpu 取到新帧时会自动归还旧槽位；切换路径
    // （enable_gpu_output(false)）、池 generation 变化、stop() 也会释放。显式 release_gpu 会清除复用。
    Consume consume_gpu(GpuFrame& out, unsigned timeout_ms, bool* reused = nullptr,
                        double* frame_age_ms = nullptr);
    // 归还槽位（generation 不匹配的旧槽位忽略）；归还当前复用槽位会同时清除复用状态。
    void release_gpu(int slot, std::uint64_t generation);

    CaptureFeedState state() const;

    // ---- 单测/诊断注入（不启动抓屏线程时手动发布帧；正式运行请勿调用） ----
    // 模拟抓屏线程发布一帧 GPU 元数据：按真实 pick 规则选 Free/Ready 槽（绝不覆盖 InUse），
    // 返回槽位索引；无可用槽返回 -1。用于确定性测试无新帧复用/并发覆盖语义。
    int inject_gpu_frame(const GpuFrame& frame);
    // 模拟抓屏线程发布一帧 CPU 像素（等价于抓屏线程拿到一帧：覆盖 latest 邮箱并计 produced/dropped）。
    void inject_cpu_frame(Frame frame);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace apex
