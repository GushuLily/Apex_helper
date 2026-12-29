#pragma once
// 抓屏模块（t2）：
//   Capture::init() -> acquire(Frame&) -> shutdown()
//   抓取范围：默认只抓 Apex 客户区中心的正方形检测区域（准星区域检测，见下）；
//            region 边长 = roi_side_px 参数（客户区短边更小时收缩），DXGI 只把该区域 CopySubresourceRegion 到小 staging，
//            Map 只回读区域像素（回读带宽随边长平方下降）。
//   主路径  ：DXGI Desktop Duplication（Apex 窗口所在显示器的 OutputDuplication）
//   回退路径：PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)，失败时 BitBlt
//
// 约定：
//   - acquire 成功时 out 为“客户区中心检测区域、紧密排列（stride = width * 4）的 BGRA 帧”，
//     out.origin_x/y 为区域相对客户区左上角的偏移，out.client_width/height 为完整客户区尺寸；
//   - DXGI 路径：GPU 侧 CopySubresourceRegion 只把中心区域拷到区域大小的 staging，
//     Map 只回读区域；区域尺寸（随配置 ROI 或客户区变化）变化时重建 staging；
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

// 纯函数：检测区域边长 = 参数值。参数夹到 [100, 1152]；非正按默认 608 处理。
//   100 就是 100×100；不强制 32 对齐（GPU/CPU 预处理与 letterbox 支持任意方形尺寸）。
int detect_region_side_for_roi(int roi_side_px) noexcept;

// 纯函数：客户区 client_width x client_height 内的中心检测区域（居中、边长 = detect_region_side_for_roi）。
//   若客户区短边小于 ROI 边长，则收缩到客户区短边（可能为奇数），保证不越出客户区。
//   非法客户区返回无效 CenterCrop。
CenterCrop center_region_for_roi(int client_width, int client_height, int roi_side_px) noexcept;

// 标题或类名中是否包含 "apex"（ASCII 不区分大小写）。纯函数，供 find_apex_window 与测试使用。
bool window_name_matches_apex(std::wstring_view title, std::wstring_view class_name);

// ---------------------------------------------------------------------------
// 游戏窗口识别（纯数据 + 纯逻辑，便于单测）
// ---------------------------------------------------------------------------
// 背景：窗口标题/类名子串匹配会误选其它含 "apex" 的顶层窗口（例如浏览器标签页
// "Apex Legends - YouTube" / EA app / 启动器），旧实现还只取 Z 序第一个匹配；
// 窗口化原点非零时，误选窗口会让 ROI 中心 / 客户区基准整体偏移，表现为坐标不准。
// 识别优先级：r5apex*.exe 进程名（权威） > 精确标题/已知游戏类 > 标题/类名子串（兼容回退）。

// 顶层窗口候选（Win32 枚举填充；纯逻辑测试可手工构造）。
struct WindowCandidate {
    std::uintptr_t hwnd = 0;
    unsigned long pid = 0;
    std::wstring process_name;  // 可执行文件名（basename），例如 L"r5apex.exe"；查询失败为空
    std::wstring title;
    std::wstring class_name;
    bool visible = false;
    bool minimized = false;
    bool tool_window = false;   // WS_EX_TOOLWINDOW
    bool owned = false;         // 有 owner（对话框/弹出层）
    bool own_process = false;   // 属于 helper 自身进程（如叠加层）
    bool top_level = true;      // EnumWindows 只枚举顶层窗口；子窗口不参与选择
    int z_order = 0;            // 枚举序号（0 = 最靠前）
    int win_left = 0;
    int win_top = 0;
    int win_right = 0;
    int win_bottom = 0;
    int client_width = 0;
    int client_height = 0;
    int client_left = 0;        // 客户区左上角（屏幕坐标）
    int client_top = 0;
    bool covers_monitor = false;  // 客户区完全覆盖其所在显示器
    bool style_popup = false;     // WS_POPUP
    bool style_caption = false;   // WS_CAPTION
    std::uint32_t style = 0;
    std::uint32_t ex_style = 0;
    unsigned dpi = 0;             // GetDpiForWindow
};

// 匹配分级（数值越大越可信；None 不参与选择）。
enum class ApexWindowMatch : int {
    None = 0,
    TitleSubstring = 1,          // 标题/类名包含 apex（兼容回退；可能误选）
    ExactTitleOrGameClass = 2,   // 标题精确为 "Apex Legends" 或已知游戏类（仍可能是同名干扰窗口）
    GameProcess = 3,             // 进程名 r5apex.exe / r5apex_dx12.exe（权威）
};

// 进程名（可带路径，只取 basename）是否为 Apex 游戏进程；大小写不敏感。
bool process_name_matches_apex(std::wstring_view process_name) noexcept;

// 单个候选的匹配分级。
ApexWindowMatch match_apex_window(const WindowCandidate& candidate) noexcept;

// 匹配分级名字（"process" / "exact-title-or-class" / "title-substring" / "none"）。
const char* apex_window_match_name(ApexWindowMatch match) noexcept;

// 候选排序：匹配分级高者优先；同级覆盖显示器者优先；再按客户区面积大者优先；最后 Z 序靠前。
// 返回 true 表示 a 严格优于 b。
bool apex_window_better(const WindowCandidate& a, const WindowCandidate& b) noexcept;

// 从候选列表选择最佳窗口下标；无可用匹配返回 candidates.size()。
// 规则：
//   - 排除：非顶层 / 不可见 / 最小化 / 工具窗口 / 有 owner / helper 自身进程 / 客户区为空。
//   - 只要存在 r5apex 进程候选（即使最小化/不可用），就绝不回退到其它仅标题匹配的窗口。
std::size_t select_apex_window_index(const std::vector<WindowCandidate>& candidates) noexcept;

// 窗口显示模式（用于状态页/日志；基于“选中窗口”的真实客户区矩形与样式）。
enum class WindowMode {
    FullscreenBorderless,  // 客户区覆盖显示器且无标题栏：无边框全屏
    Fullscreen,            // 客户区覆盖显示器但有标题栏样式
    BorderlessWindow,      // 无标题栏但未覆盖显示器
    Windowed,              // 普通窗口化
};
WindowMode classify_window_mode(const CaptureRect& client_on_screen, const CaptureRect& monitor_rect,
                                bool style_popup, bool style_caption) noexcept;
const char* window_mode_label(WindowMode mode) noexcept;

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

// 查找 Apex 窗口：枚举可见顶层窗口，按进程名（r5apex*.exe）优先、标题/类名回退的纯逻辑打分选择；
// 排除 helper 自身窗口、工具窗口、有 owner 的弹出层、最小化窗口；找不到返回 nullptr。
// 每次完整枚举会按需把全部可见顶层窗口的标题/类名/pid/进程名/矩形/样式写入窗口探针日志
// （默认 <exe 目录>/_scratch/window_probe.log，可用环境变量 APEX_WINDOW_PROBE_PATH 覆盖）。
// 调用方（引擎）轮询重试；窗口选择变化由 Capture::ensure_window 的周期重扫自动切换。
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

    // 更新检测区域边长（px；clamp 到 [100,1152]；非正按默认 608 处理）。
    // 下一次 acquire 生效；区域尺寸变化会自动重建 staging。线程安全：仅由抓屏线程调用。
    void set_roi_side_px(int roi_side_px) noexcept;
    int roi_side_px() const noexcept;

    // 最近一次错误或回退原因（UTF-8，诊断用）。init 成功走 DXGI 路径时清空。
    const std::string& last_error() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace apex
