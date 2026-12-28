#pragma once
// 抓屏模块（t2）：
//   Capture::init() -> acquire(Frame&) -> shutdown()
//   抓取范围：默认只抓 Apex 客户区中心的正方形检测区域（准星区域检测，见下）；
//            region 由 FOV 半径推导，DXGI 只把该区域 CopySubresourceRegion 到小 staging，
//            Map 只回读区域像素（回读带宽随边长平方下降）。
//   主路径  ：DXGI Desktop Duplication（Apex 窗口所在显示器的 OutputDuplication）
//   回退路径：PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)，失败时 BitBlt
//
// 约定：
//   - acquire 成功时 out 为“客户区中心检测区域、紧密排列（stride = width * 4）的 BGRA 帧”，
//     out.origin_x/y 为区域相对客户区左上角的偏移，out.client_width/height 为完整客户区尺寸；
//   - DXGI 路径：GPU 侧 CopySubresourceRegion 只把中心区域拷到区域大小的 staging，
//     Map 只回读区域；区域尺寸（随 FOV 或客户区变化）变化时重建 staging；
//   - 回退路径 PrintWindow/BitBlt 仍抓客户区（其接口限制），随后在 CPU 侧裁出同一中心区域；
//   - acquire 返回 false 表示这一轮没有新帧（AcquireNextFrame 超时 / 仅光标更新 /
//     窗口最小化、隐藏或已不存在 / 抓取失败），此时 out 保持调用前的内容不变；
//   - Capture 非线程安全：同一实例只能由一个线程使用（典型用法：引擎抓帧循环线程）。
//   - 坐标映射/裁剪的纯逻辑以自由函数暴露，便于单元测试与复用。
//
// 零拷贝 GPU 路径（可选，供 CaptureFeed/Detector 使用）：
//   AcquireNextFrame 返回的桌面纹理本身带 D3D11_BIND_SHADER_RESOURCE，可直接作为计算着色器 SRV；
//   D3D11 compute 在抓屏设备上完成 中心区域裁切 + RGBA/BGRA→RGB + letterbox/双线性缩放 + 归一化，
//   把 float32 NCHW 结果写进 model_size² 的共享结构化缓冲（UAV，最多 kMaxGpuSlots 个槽位）。
//   推理侧的 D3D12/DML 设备必须建在同一适配器上，用 OpenSharedHandle 打开同一缓冲直接作为
//   DirectML 输入（OrtDmlApi::CreateGPUAllocationFromD3DResource + DML 显存 OrtValue）——
//   全程不经过 staging Map / CPU memcpy / CPU 预处理 / 上传。共享缓冲只在同进程内通过共享句柄传递。

#include "types.hpp"

#include <Windows.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace apex {

// AcquireNextFrame 默认等待上限（事件驱动：帧一到立即返回，不按显示器刷新率对齐）。
// 实测 1ms 短轮询会漏掉 ~25% 帧（超时边界与 DWM 呈现时机错位），2ms 仍漏 ~1.5%，20ms 不漏且
// 空闲时仅 50 次/秒唤醒；超时/仅光标更新后直接重试（调用本身已等待，不额外 sleep，也不 busy-spin）。
inline constexpr unsigned kDefaultAcquireTimeoutMs = 20;
// 零拷贝 GPU 输入槽位数（抓屏线程写一个、邮箱保留最新、推理读取一个）。
inline constexpr int kMaxGpuSlots = 3;

// 一次 acquire 的分段耗时（steady_clock，毫秒）。
//   frame_wait       : AcquireNextFrame 等待新帧（含调用内重试）
//   gpu_copy         : CopySubresourceRegion 提交（staging 路径）
//   map_wait         : Map 等待回读就绪（staging 路径；DO_NOT_WAIT 轮询时含轮询）
//   memcpy           : staging → Frame 的 CPU 拷贝（staging 路径）
//   gpu_preprocess   : 零拷贝路径的 D3D11 compute 提交 + 等待完成（抓屏线程，与推理并行）
//   total_ms         : 本次 acquire 调用墙钟时间
//   attempts/timeouts/cursor_only : AcquireNextFrame 调用次数 / 超时无新帧次数 / 仅光标更新次数
struct CaptureTimings {
    double frame_wait_ms = 0.0;
    double gpu_copy_ms = 0.0;
    double map_wait_ms = 0.0;
    double memcpy_ms = 0.0;
    double gpu_preprocess_ms = 0.0;
    double total_ms = 0.0;
    unsigned attempts = 0;
    unsigned timeouts = 0;
    unsigned cursor_only = 0;
    bool got_frame = false;
};

// 零拷贝路径产出的一帧元数据（像素在共享缓冲槽位里，CPU 不可见）。
struct GpuFrame {
    int width = 0;
    int height = 0;
    int origin_x = 0;
    int origin_y = 0;
    int client_width = 0;
    int client_height = 0;
    int slot = -1;
    std::uint64_t generation = 0;
};

// 抓屏设备所在适配器（推理侧据此把 D3D12/DML 建在同一适配器，实现同设备零拷贝绑定）。
struct CaptureGpuHost {
    bool dxgi_ready = false;
    std::uint64_t adapter_luid = 0;
    int adapter_index = -1;
};

// 零拷贝 GPU 输入池信息。handles 为 D3D11 共享缓冲句柄（同进程内 D3D12 OpenSharedHandle 使用）。
struct GpuInputPool {
    bool ready = false;
    std::uint64_t generation = 0;   // 池/设备重建即递增；消费侧据此重新绑定
    std::uint64_t adapter_luid = 0;
    int model_size = 0;
    bool input_255 = false;
    int slot_count = 0;
    int buffer_bytes = 0;
    std::array<HANDLE, kMaxGpuSlots> handles{};
};

// 像素矩形（右/下为开区间）。left/top 可为虚拟桌面负坐标。
struct CaptureRect {
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;

    int width() const noexcept { return right > left ? right - left : 0; }
    int height() const noexcept { return bottom > top ? bottom - top : 0; }
    bool empty() const noexcept { return width() <= 0 || height() <= 0; }
};

// 中心检测区域（相对 Apex 客户区左上角的像素矩形；当前为正方形）。
struct CenterCrop {
    int left = 0;
    int top = 0;
    int width = 0;
    int height = 0;

    bool valid() const noexcept {
        return left >= 0 && top >= 0 && width > 0 && height > 0;
    }
};

// 纯函数：由吸附范围 FOV 半径推导检测区域边长（不依赖客户区）。
//   side = round_up_to_32(2 * ceil(clamp(fov,40,480)) + 2*96)，clamp 到 [288, 1152]。
//   FOV 边界目标距中心 <= fov，而区域半边长 >= ceil(fov)+96，保证目标（及其余量）在区域内。
int detect_region_side_for_fov(float fov_radius_px) noexcept;

// 纯函数：客户区 client_width x client_height 内的中心检测区域（居中、边长同上，
// 若客户区短边小于边长则收缩到短边偶数像素，保证不越出客户区）。
// 非法客户区返回无效 CenterCrop；fov 非有限/非正按默认 200 处理，超过 480 按 480 处理。
CenterCrop center_region_for_fov(int client_width, int client_height,
                                 float fov_radius_px) noexcept;

// 标题或类名中是否包含 "apex"（ASCII 不区分大小写）。纯函数，供 find_apex_window 与测试使用。
bool window_name_matches_apex(std::wstring_view title, std::wstring_view class_name);

// 把屏幕坐标（虚拟桌面坐标）中的客户区矩形映射到某显示器桌面纹理内的像素矩形。
//   client_on_screen : 窗口客户区在屏幕上的矩形（GetClientRect + ClientToScreen）
//   output_origin_x/y: 显示器桌面原点（DXGI_OUTPUT_DESC.DesktopCoordinates.left/top）
//   desktop_width/h  : 桌面纹理尺寸
// 结果夹紧到 [0, desktop_width) x [0, desktop_height)；与显示器完全无交集或输入非法时返回空矩形。
CaptureRect map_client_to_desktop(const CaptureRect& client_on_screen,
                                  int output_origin_x,
                                  int output_origin_y,
                                  int desktop_width,
                                  int desktop_height);

// 从 BGRA 源图像裁剪 region 到紧密排列的 Frame（行跨度 = width * 4）。
//   region  : 相对源图像素坐标，越界部分自动夹紧
//   src_stride : 源图每行字节数（必须 >= src_width * 4，可大于，如 D3D11_MAPPED_SUBRESOURCE.RowPitch）
// 成功返回 true；参数非法或裁剪结果为空时返回 false，此时 out 被清空（宽度/高度为 0，pixels 为空）。
bool crop_bgra(const std::uint8_t* src,
               int src_width,
               int src_height,
               int src_stride,
               const CaptureRect& region,
               Frame& out);

// 查找 Apex 窗口：按 Z 序（最靠前优先）枚举可见、未最小化、客户区非空的顶层窗口，
// 标题或类名含 "apex"（ASCII 不区分大小写）即匹配；跳过本进程自己的窗口（如叠加层）。
// 找不到返回 nullptr，调用方（引擎）轮询重试。
HWND find_apex_window();

class Capture {
public:
    enum class Mode {
        None,                // 未初始化 / 已 shutdown
        DesktopDuplication,  // 主路径：DXGI OutputDuplication
        PrintWindow,         // 回退路径：PrintWindow + BitBlt
    };

    Capture();
    ~Capture();
    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;

    // 初始化。hwnd 为空或已失效时自动调用 find_apex_window()；找不到窗口返回 false。
    // timeout_ms 为 AcquireNextFrame 等待新帧的上限（默认 20ms；事件驱动，帧到即返回）。超时即本轮丢帧（acquire 返回 false），
    //   调用方下一轮重试即可；传 0 表示完全非阻塞（立即返回）。
    // DXGI 不可用（显示器不匹配、DuplicateOutput 被占用/不支持等）时自动回退到 PrintWindow：
    //   只要窗口有效就返回 true，用 mode()/using_fallback() 查询当前路径，last_error() 查看回退原因。
    bool init(HWND hwnd = nullptr, unsigned timeout_ms = kDefaultAcquireTimeoutMs);

    // 抓取一帧。返回 true 表示 out 是本轮得到的新帧（已裁剪到客户区）；
    // 返回 false 表示没有新帧或抓取失败，out 保持不变。
    bool acquire(Frame& out);

    // ---- 零拷贝 GPU 路径（仅 DXGI 路径可用；与 acquire 互斥使用，均应由抓屏线程调用） ----
    // 配置/重建 GPU 预处理池（model_size² 输入，input_255 决定是否保留 0..255）。
    // 需在 acquire_gpu 之前调用；尺寸/归一化不变时为空操作。仅抓屏线程调用。
    bool prepare_gpu_input(int model_size, bool input_255);
    // 当前 GPU 预处理池（ready=false 表示不可用）。线程安全（可由其它线程读取快照）。
    GpuInputPool gpu_pool() const noexcept;
    // 抓屏设备所在适配器；DXGI 未就绪时 dxgi_ready=false。
    CaptureGpuHost gpu_host() const noexcept;
    // 零拷贝抓一帧：把预处理结果写进调用方选定的槽位（调用方负责保证槽位不被推理侧占用）。
    // 返回 false 表示本轮无新帧/失败（out 不变）；元数据写入 out（width/height/origin/client）。
    bool acquire_gpu(int slot, GpuFrame& out);
    // 最近一次 acquire/acquire_gpu 的分段耗时（抓屏线程写、抓屏线程读）。
    const CaptureTimings& last_timings() const noexcept;
    // 环境诊断文本（多段一行）：模式、超时、显示器刷新率、适配器清单与所用适配器、
    // 客户区尺寸与窗口状态（窗口化/无边框全屏/覆盖显示器）。按需查询（枚举适配器），
    // 建议抓屏线程约 1 秒调用一次并缓存；不要每帧调用。
    std::string environment() const;

    // 释放全部设备资源，mode 回到 None。可重复调用。
    void shutdown();

    bool initialized() const noexcept;
    Mode mode() const noexcept;
    bool using_fallback() const noexcept;
    HWND window() const noexcept;

    // 更新检测区域对应的吸附范围（px；clamp 到 [40,480]；非有限值按 200 处理）。
    // 下一次 acquire 生效；区域尺寸变化会自动重建 staging。线程安全：仅由抓屏线程调用。
    void set_fov_radius(float fov_radius_px) noexcept;
    float fov_radius_px() const noexcept;

    // 最近一次错误或回退原因（UTF-8，诊断用）。init 成功走 DXGI 路径时清空。
    const std::string& last_error() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace apex
