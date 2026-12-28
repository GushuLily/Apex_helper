#include "capture.hpp"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "inference.hpp"  // make_letterbox：GPU 预处理与 CPU 预处理共用同一 letterbox 参数

#ifndef PW_RENDERFULLCONTENT
#define PW_RENDERFULLCONTENT 0x00000002
#endif

using Microsoft::WRL::ComPtr;

namespace apex {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

std::string wide_to_utf8(const wchar_t* w) {
    if (w == nullptr || *w == L'\0') return {};
    const int need = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (need <= 1) return {};
    std::string out(static_cast<std::size_t>(need - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), need, nullptr, nullptr);
    return out;
}

// DXGI 适配器类别（仅诊断显示用）：软件渲染 / 独显（专用显存 >= 1GB）/ 核显·共享。
std::string adapter_kind_text(const DXGI_ADAPTER_DESC1& d) {
    if ((d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) return "软件";
    return d.DedicatedVideoMemory >= (1024ull * 1024ull * 1024ull) ? "独显" : "核显/共享";
}

// 显示器当前刷新率（输出设备名形如 \\.\DISPLAY1）；取不到返回 0。
int query_refresh_hz(const wchar_t* device_name) {
    if (device_name == nullptr || *device_name == L'\0') return 0;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (EnumDisplaySettingsW(device_name, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency > 1) {
        return static_cast<int>(dm.dmDisplayFrequency);
    }
    return 0;
}

// 零拷贝 GPU 预处理计算着色器：直接读 AcquireNextFrame 的桌面纹理（SRV），
// 在抓屏设备上完成 裁切（region_left/top/w/h）→ BGRA 采样 → letterbox/双线性缩放 →
// 归一化 → float32 NCHW 写入共享结构化缓冲（3*S*S 个 float）。
// 数学与 inference.cpp 的 CPU 预处理保持一致：双线性采样中心对齐、边缘 clamp、
// letterbox 填充 114（input_255=false 时按 /255 归一化）。唯一差别是 UNORM 采样已 /255，
// 因而 out_scale = input_255 ? 255 : 1。
const char* const kGpuPreprocessShader = R"HLSL(
cbuffer Params : register(b0) {
    uint region_left;
    uint region_top;
    uint region_w;
    uint region_h;
    uint resized_w;
    uint resized_h;
    uint pad_x;
    uint pad_y;
    uint model_size;
    float out_scale;
    float pad_value;
    uint pad0;
    uint pad1;
};
Texture2D<float4> src : register(t0);
RWStructuredBuffer<float> dst : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = model_size * model_size;
    if (idx >= total) return;
    uint ox = idx % model_size;
    uint oy = idx / model_size;
    float r = pad_value;
    float g = pad_value;
    float b = pad_value;
    if (ox >= pad_x && ox < pad_x + resized_w && oy >= pad_y && oy < pad_y + resized_h) {
        float dx = (float)(ox - pad_x);
        float dy = (float)(oy - pad_y);
        float sx = (dx + 0.5f) * (float)region_w / (float)resized_w - 0.5f;
        float sy = (dy + 0.5f) * (float)region_h / (float)resized_h - 0.5f;
        sx = clamp(sx, 0.0f, (float)(region_w - 1));
        sy = clamp(sy, 0.0f, (float)(region_h - 1));
        int ix0 = (int)floor(sx);
        int iy0 = (int)floor(sy);
        int ix1 = min(ix0 + 1, (int)region_w - 1);
        int iy1 = min(iy0 + 1, (int)region_h - 1);
        float wx = clamp(sx - (float)ix0, 0.0f, 1.0f);
        float wy = clamp(sy - (float)iy0, 0.0f, 1.0f);
        int bx0 = (int)region_left + ix0;
        int by0 = (int)region_top + iy0;
        int bx1 = (int)region_left + ix1;
        int by1 = (int)region_top + iy1;
        float4 p00 = src.Load(int3(bx0, by0, 0));
        float4 p10 = src.Load(int3(bx1, by0, 0));
        float4 p01 = src.Load(int3(bx0, by1, 0));
        float4 p11 = src.Load(int3(bx1, by1, 0));
        float w00 = (1.0f - wx) * (1.0f - wy);
        float w10 = wx * (1.0f - wy);
        float w01 = (1.0f - wx) * wy;
        float w11 = wx * wy;
        r = (p00.r * w00 + p10.r * w10 + p01.r * w01 + p11.r * w11) * out_scale;
        g = (p00.g * w00 + p10.g * w10 + p01.g * w01 + p11.g * w11) * out_scale;
        b = (p00.b * w00 + p10.b * w10 + p01.b * w01 + p11.b * w11) * out_scale;
    }
    dst[idx] = r;
    dst[total + idx] = g;
    dst[2 * total + idx] = b;
}
)HLSL";

// 与 kGpuPreprocessShader 的 cbuffer 布局一致（16 字节对齐，总 64 字节）。
struct GpuParams {
    UINT region_left;
    UINT region_top;
    UINT region_w;
    UINT region_h;
    UINT resized_w;
    UINT resized_h;
    UINT pad_x;
    UINT pad_y;
    UINT model_size;
    float out_scale;
    float pad_value;
    UINT pad0;
    UINT pad1;
};
static_assert(sizeof(GpuParams) <= 64, "GpuParams must fit the 64-byte constant buffer");

// 仓库根（源码路径 <root>/src/capture.cpp）：仅用于可选的一次性 GPU 预处理自检标记/日志。
std::filesystem::path repo_root_from_file() {
    std::error_code ec;
    const std::filesystem::path source =
        std::filesystem::absolute(std::filesystem::path(__FILE__), ec);
    return source.parent_path().parent_path();
}

// ---- 文本匹配 ----

bool contains_apex_ci(std::wstring_view text) noexcept {
    if (text.size() < 4) return false;
    const auto lower = [](wchar_t c) noexcept -> wchar_t {
        return (c >= L'A' && c <= L'Z') ? static_cast<wchar_t>(c - L'A' + L'a') : c;
    };
    for (std::size_t i = 0; i + 4 <= text.size(); ++i) {
        if (lower(text[i]) == L'a' && lower(text[i + 1]) == L'p' &&
            lower(text[i + 2]) == L'e' && lower(text[i + 3]) == L'x') {
            return true;
        }
    }
    return false;
}

// ---- 矩形/裁剪 ----

CaptureRect intersect_rect(const CaptureRect& a, const CaptureRect& b) noexcept {
    const int left = std::max(a.left, b.left);
    const int top = std::max(a.top, b.top);
    const int right = std::min(a.right, b.right);
    const int bottom = std::min(a.bottom, b.bottom);
    if (right <= left || bottom <= top) return CaptureRect{};
    return CaptureRect{left, top, right, bottom};
}

// ---- Win32 辅助 ----

std::string hr_error(const char* what, HRESULT hr) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s failed (HRESULT=0x%08X)", what,
                  static_cast<unsigned int>(hr));
    return std::string(buf);
}

bool all_zero(const std::uint8_t* data, std::size_t bytes) noexcept {
    for (std::size_t i = 0; i < bytes; ++i) {
        if (data[i] != 0) return false;
    }
    return true;
}

float sanitize_fov(float fov) noexcept {
    if (!std::isfinite(fov) || fov <= 0.0f) return 200.0f;
    return std::clamp(fov, static_cast<float>(kAimFovMinPx), static_cast<float>(kAimFovMaxPx));
}

// PrintWindow/BitBlt 回退使用的客户区大小、32 位、top-down DIB。
class ClientDib {
public:
    ClientDib(int width, int height) {
        dc_ = CreateCompatibleDC(nullptr);
        if (!dc_) return;
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = width;
        bmi.bmiHeader.biHeight = -height;  // 负高度 = top-down，行序与屏幕一致
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        bitmap_ = CreateDIBSection(dc_, &bmi, DIB_RGB_COLORS, &bits_, nullptr, 0);
        if (!bitmap_) return;
        old_ = SelectObject(dc_, bitmap_);
    }
    ~ClientDib() {
        if (old_ && old_ != HGDI_ERROR) SelectObject(dc_, old_);
        if (bitmap_) DeleteObject(bitmap_);
        if (dc_) DeleteDC(dc_);
    }
    ClientDib(const ClientDib&) = delete;
    ClientDib& operator=(const ClientDib&) = delete;

    bool ok() const noexcept {
        return dc_ != nullptr && bitmap_ != nullptr && old_ != nullptr && old_ != HGDI_ERROR &&
               bits_ != nullptr;
    }
    HDC dc() const noexcept { return dc_; }
    std::uint8_t* bits() const noexcept { return static_cast<std::uint8_t*>(bits_); }

    void clear(std::size_t bytes) noexcept {
        if (bits_) std::memset(bits_, 0, bytes);
    }

private:
    HDC dc_ = nullptr;
    HBITMAP bitmap_ = nullptr;
    HGDIOBJ old_ = nullptr;
    void* bits_ = nullptr;
};

struct ApexSearch {
    DWORD own_pid = 0;
    HWND found = nullptr;
};

BOOL CALLBACK enum_apex_windows(HWND hwnd, LPARAM lparam) {
    auto* search = reinterpret_cast<ApexSearch*>(lparam);
    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == search->own_pid) return TRUE;  // 跳过本进程窗口（叠加层）
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return TRUE;

    wchar_t title[512] = {};
    wchar_t cls[256] = {};
    GetWindowTextW(hwnd, title, static_cast<int>(std::size(title)));
    GetClassNameW(hwnd, cls, static_cast<int>(std::size(cls)));
    if (!window_name_matches_apex(title, cls)) return TRUE;

    RECT rc{};
    if (!GetClientRect(hwnd, &rc)) return TRUE;
    if (rc.right - rc.left <= 0 || rc.bottom - rc.top <= 0) return TRUE;

    // EnumWindows 按 Z 序回调：第一个满足条件的窗口就是结果。
    search->found = hwnd;
    return FALSE;
}

}  // namespace

// ---- 自由函数 ----

bool window_name_matches_apex(std::wstring_view title, std::wstring_view class_name) {
    return contains_apex_ci(title) || contains_apex_ci(class_name);
}

CaptureRect map_client_to_desktop(const CaptureRect& client_on_screen,
                                  int output_origin_x,
                                  int output_origin_y,
                                  int desktop_width,
                                  int desktop_height) {
    if (desktop_width <= 0 || desktop_height <= 0) return CaptureRect{};
    if (client_on_screen.empty()) return CaptureRect{};
    // 屏幕坐标 -> 该显示器桌面纹理坐标（显示器桌面原点可能为负，如副屏在主屏左侧/上方）。
    const CaptureRect on_desktop{client_on_screen.left - output_origin_x,
                                 client_on_screen.top - output_origin_y,
                                 client_on_screen.right - output_origin_x,
                                 client_on_screen.bottom - output_origin_y};
    // 窗口部分移出显示器时只保留可见部分。
    return intersect_rect(on_desktop, CaptureRect{0, 0, desktop_width, desktop_height});
}

bool crop_bgra(const std::uint8_t* src,
               int src_width,
               int src_height,
               int src_stride,
               const CaptureRect& region,
               Frame& out) {
    out.clear();
    if (!src || src_width <= 0 || src_height <= 0) return false;
    if (src_width > (INT_MAX / 4) || src_stride < src_width * 4) return false;

    const CaptureRect clamped = intersect_rect(region, CaptureRect{0, 0, src_width, src_height});
    if (clamped.empty()) return false;

    const int w = clamped.width();
    const int h = clamped.height();
    const std::size_t row_bytes = static_cast<std::size_t>(w) * 4u;
    out.pixels.resize(row_bytes * static_cast<std::size_t>(h));
    const bool contiguous =
        clamped.left == 0 && w == src_width && src_stride == src_width * 4;
    if (contiguous) {
        // 区域占满源图整行且源行紧密排列：单次整块拷贝（客户区大小 staging 的常见路径）。
        const std::uint8_t* s =
            src + static_cast<std::size_t>(clamped.top) * static_cast<std::size_t>(src_stride);
        std::memcpy(out.pixels.data(), s, row_bytes * static_cast<std::size_t>(h));
    } else {
        for (int y = 0; y < h; ++y) {
            const std::uint8_t* s = src +
                                    static_cast<std::size_t>(clamped.top + y) *
                                        static_cast<std::size_t>(src_stride) +
                                    static_cast<std::size_t>(clamped.left) * 4u;
            std::uint8_t* d = out.pixels.data() + static_cast<std::size_t>(y) * row_bytes;
            std::memcpy(d, s, row_bytes);  // 逐行复制，去掉源图行尾填充
        }
    }
    out.width = w;
    out.height = h;
    return true;
}

int detect_region_side_for_fov(float fov_radius_px) noexcept {
    const float fov = sanitize_fov(fov_radius_px);
    const int radius = static_cast<int>(std::ceil(static_cast<double>(fov)));
    int side = 2 * radius + 2 * kDetectRegionMarginPx;
    const int align = kDetectRegionAlignPx;
    side = ((side + align - 1) / align) * align;
    return std::clamp(side, kDetectRegionMinSidePx, kDetectRegionMaxSidePx);
}

CenterCrop center_region_for_fov(int client_width, int client_height,
                                 float fov_radius_px) noexcept {
    CenterCrop crop{};
    if (client_width <= 0 || client_height <= 0) return crop;
    int side = detect_region_side_for_fov(fov_radius_px);
    const int client_min = std::min(client_width, client_height);
    if (side > client_min) {
        // 客户区小于理想区域（极小的窗口化尺寸）：收缩到客户区短边并保持偶数边长，
        // 使区域仍居中（此时 FOV 覆盖范围会受客户区大小限制）。
        side = std::max(2, client_min & ~1);
    }
    if (side <= 0 || side > client_width || side > client_height) return crop;
    crop.left = (client_width - side) / 2;
    crop.top = (client_height - side) / 2;
    crop.width = side;
    crop.height = side;
    return crop;
}

HWND find_apex_window() {
    ApexSearch search;
    search.own_pid = GetCurrentProcessId();
    EnumWindows(enum_apex_windows, reinterpret_cast<LPARAM>(&search));
    return search.found;
}

// ---- Capture::Impl ----

struct Capture::Impl {
    HWND hwnd = nullptr;
    UINT timeout_ms = kDefaultAcquireTimeoutMs;
    Mode mode = Mode::None;
    std::string last_error;
    CaptureTimings last_timings;

    // DXGI 资源（仅 DesktopDuplication 模式有效）。
    ComPtr<ID3D11Device> dev_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<IDXGIOutputDuplication> dup_;
    ComPtr<ID3D11Texture2D> staging_;
    int staging_w_ = 0;
    int staging_h_ = 0;
    HMONITOR output_monitor_ = nullptr;
    CaptureRect output_rect_;  // 显示器在虚拟桌面中的矩形（屏幕坐标）
    int desktop_w_ = 0;
    int desktop_h_ = 0;
    float fov_radius_px_ = 200.0f;

    // 环境诊断（init_dxgi 时记录）。
    UINT feature_level_ = 0;
    UINT64 adapter_luid_ = 0;
    int adapter_index_ = -1;
    std::string adapter_name_;
    std::string adapter_kind_;
    UINT64 adapter_dedicated_ = 0;
    std::string output_device_name_;
    int refresh_hz_ = 0;
    int output_index_ = 0;

    // 零拷贝 GPU 预处理（D3D11 compute + 共享结构化缓冲池）。
    int gpu_model_size_ = 0;   // 期望配置（prepare_gpu_input 设置，跨设备重建保留）
    bool gpu_input_255_ = false;
    bool gpu_pool_ready_ = false;
    int gpu_pool_model_size_ = 0;
    bool gpu_pool_input_255_ = false;
    int gpu_pool_buffer_bytes_ = 0;
    std::uint64_t gpu_pool_generation_ = 0;
    std::string gpu_note_;
    int gpu_verify_state_ = 0;  // 0 = 尚未检查可选自检；1 = 已执行/跳过（_scratch/gpu_verify.on）
    ComPtr<ID3D11ComputeShader> gpu_cs_;
    ComPtr<ID3D11Buffer> gpu_cb_;
    ComPtr<ID3D11Query> gpu_query_;
    std::array<ComPtr<ID3D11Buffer>, kMaxGpuSlots> gpu_buffers_;
    std::array<ComPtr<ID3D11UnorderedAccessView>, kMaxGpuSlots> gpu_uavs_;
    std::array<HANDLE, kMaxGpuSlots> gpu_handles_{};

    struct RegionPlan {
        int client_w = 0;
        int client_h = 0;
        int client_left_in_tex = 0;
        int client_top_in_tex = 0;
        CaptureRect region;
    };

    bool init_dxgi();
    void release_gpu_pool();
    void release_gpu_device_objects();
    void release_dxgi();
    void release_all();
    bool ensure_window();
    bool client_rect_on_screen(CaptureRect& out) const;
    bool make_region_plan(RegionPlan& plan);
    bool build_gpu_pool();
    void verify_gpu_preprocess(ID3D11Texture2D* desktop, const CaptureRect& region, int w, int h,
                               int slot, const Letterbox& lb);
    bool acquire_dxgi(Frame& out);
    bool acquire_gpu_impl(int slot, GpuFrame& out);
    bool acquire_gdi_inner(Frame& out);
    bool acquire_gdi(Frame& out);
    // DXGI 无法继续使用时切到 PrintWindow 回退，并记录原因。
    void degrade_to_gdi(const std::string& reason);
    std::string environment_text() const;
};

void Capture::Impl::release_gpu_pool() {
    for (auto& uav : gpu_uavs_) uav.Reset();
    for (auto& buf : gpu_buffers_) buf.Reset();
    gpu_handles_.fill(nullptr);
    gpu_pool_ready_ = false;
    gpu_pool_model_size_ = 0;
    gpu_pool_input_255_ = false;
    gpu_pool_buffer_bytes_ = 0;
}

void Capture::Impl::release_gpu_device_objects() {
    gpu_cs_.Reset();
    gpu_cb_.Reset();
    gpu_query_.Reset();
    gpu_note_.clear();
}

void Capture::Impl::release_dxgi() {
    release_gpu_pool();
    release_gpu_device_objects();
    staging_.Reset();
    staging_w_ = 0;
    staging_h_ = 0;
    dup_.Reset();
    ctx_.Reset();
    dev_.Reset();
    output_monitor_ = nullptr;
    output_rect_ = CaptureRect{};
    desktop_w_ = 0;
    desktop_h_ = 0;
    feature_level_ = 0;
    adapter_luid_ = 0;
    adapter_index_ = -1;
    adapter_name_.clear();
    adapter_kind_.clear();
    adapter_dedicated_ = 0;
    output_device_name_.clear();
    refresh_hz_ = 0;
    output_index_ = 0;
}

void Capture::Impl::release_all() {
    release_dxgi();
    gpu_model_size_ = 0;
    gpu_input_255_ = false;
    hwnd = nullptr;
    mode = Mode::None;
    last_error.clear();
    last_timings = CaptureTimings{};
}

void Capture::Impl::degrade_to_gdi(const std::string& reason) {
    release_dxgi();
    mode = Mode::PrintWindow;
    last_error = reason;
}

// 窗口句柄失效（游戏重启等）时尝试重新查找一次；最小化/隐藏时本轮不出帧。
bool Capture::Impl::ensure_window() {
    if (!IsWindow(hwnd)) {
        const HWND found = find_apex_window();
        if (!found) {
            last_error = "Apex window not found";
            return false;
        }
        hwnd = found;
    }
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return false;
    return true;
}

bool Capture::Impl::client_rect_on_screen(CaptureRect& out) const {
    RECT rc{};
    if (!GetClientRect(hwnd, &rc)) return false;
    const int w = rc.right - rc.left;
    const int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) return false;
    POINT origin{0, 0};
    if (!ClientToScreen(hwnd, &origin)) return false;
    out = CaptureRect{origin.x, origin.y, origin.x + w, origin.y + h};
    return true;
}

// 创建/重建 DXGI 资源：定位 Apex 窗口所在显示器 -> 在该显示器的适配器上建 D3D11 设备 ->
// DuplicateOutput -> 桌面大小的 BGRA staging 纹理。失败时不留半成品，原因写入 last_error。
bool Capture::Impl::init_dxgi() {
    release_dxgi();
    if (!hwnd || !IsWindow(hwnd)) {
        last_error = "Apex window not found";
        return false;
    }

    const HMONITOR target_monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);

    ComPtr<IDXGIFactory1> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        last_error = hr_error("CreateDXGIFactory1", hr);
        return false;
    }

    // 找到与窗口所在显示器匹配的 output。必须用拥有该 output 的适配器建 D3D11 设备，
    // 否则多显卡/混合显卡机器上 DuplicateOutput 会跨适配器失败。
    ComPtr<IDXGIAdapter1> adapter;
    UINT output_index = 0;
    UINT chosen_adapter_index = 0;
    DXGI_OUTPUT_DESC output_desc{};
    for (UINT ai = 0; !adapter && ai < 32u; ++ai) {
        ComPtr<IDXGIAdapter1> candidate;
        hr = factory->EnumAdapters1(ai, &candidate);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr)) break;
        for (UINT oi = 0; oi < 16u; ++oi) {
            ComPtr<IDXGIOutput> output;
            hr = candidate->EnumOutputs(oi, &output);
            if (hr == DXGI_ERROR_NOT_FOUND) break;
            if (FAILED(hr)) break;
            DXGI_OUTPUT_DESC desc{};
            if (FAILED(output->GetDesc(&desc)) || !desc.AttachedToDesktop) continue;
            if (MonitorFromRect(&desc.DesktopCoordinates, MONITOR_DEFAULTTONEAREST) !=
                target_monitor) {
                continue;
            }
            adapter = candidate;
            output_index = oi;
            chosen_adapter_index = ai;
            output_desc = desc;
            break;
        }
    }
    if (!adapter) {
        last_error = "No DXGI output matches the monitor of the Apex window";
        return false;
    }
    DXGI_ADAPTER_DESC1 adapter_desc{};
    adapter->GetDesc1(&adapter_desc);

    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    D3D_FEATURE_LEVEL feature_level{};
    constexpr D3D_FEATURE_LEVEL kLevels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0,
                                             D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
    constexpr UINT kFlags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    hr = D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, kFlags, kLevels,
                           static_cast<UINT>(std::size(kLevels)), D3D11_SDK_VERSION, &device,
                           &feature_level, &context);
    if (hr == E_INVALIDARG) {
        // 旧运行时可能不认识 11_1：去掉它再试一次。
        hr = D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, kFlags, kLevels + 1,
                               static_cast<UINT>(std::size(kLevels)) - 1u, D3D11_SDK_VERSION,
                               &device, &feature_level, &context);
    }
    if (FAILED(hr)) {
        last_error = hr_error("D3D11CreateDevice", hr);
        return false;
    }

    ComPtr<IDXGIOutput> output;
    hr = adapter->EnumOutputs(output_index, &output);
    if (FAILED(hr)) {
        last_error = hr_error("IDXGIAdapter::EnumOutputs", hr);
        return false;
    }
    ComPtr<IDXGIOutput1> output1;
    hr = output.As(&output1);
    if (FAILED(hr)) {
        last_error = hr_error("QueryInterface(IDXGIOutput1)", hr);
        return false;
    }
    ComPtr<IDXGIOutputDuplication> duplication;
    hr = output1->DuplicateOutput(device.Get(), &duplication);
    if (FAILED(hr)) {
        last_error = hr_error("IDXGIOutput1::DuplicateOutput", hr);
        return false;
    }

    const int desktop_w =
        static_cast<int>(output_desc.DesktopCoordinates.right - output_desc.DesktopCoordinates.left);
    const int desktop_h =
        static_cast<int>(output_desc.DesktopCoordinates.bottom - output_desc.DesktopCoordinates.top);
    if (desktop_w <= 0 || desktop_h <= 0) {
        last_error = "Invalid DXGI output size";
        return false;
    }

    dev_ = std::move(device);
    ctx_ = std::move(context);
    dup_ = std::move(duplication);
    feature_level_ = static_cast<UINT>(feature_level);
    adapter_luid_ = (static_cast<UINT64>(adapter_desc.AdapterLuid.HighPart) << 32) |
                    static_cast<UINT64>(adapter_desc.AdapterLuid.LowPart);
    adapter_index_ = static_cast<int>(chosen_adapter_index);
    adapter_name_ = wide_to_utf8(adapter_desc.Description);
    adapter_kind_ = adapter_kind_text(adapter_desc);
    adapter_dedicated_ = static_cast<UINT64>(adapter_desc.DedicatedVideoMemory);
    output_device_name_ = wide_to_utf8(output_desc.DeviceName);
    refresh_hz_ = query_refresh_hz(output_desc.DeviceName);
    output_index_ = static_cast<int>(output_index);
    output_monitor_ = MonitorFromRect(&output_desc.DesktopCoordinates, MONITOR_DEFAULTTONEAREST);
    output_rect_ = CaptureRect{output_desc.DesktopCoordinates.left,
                               output_desc.DesktopCoordinates.top,
                               output_desc.DesktopCoordinates.right,
                               output_desc.DesktopCoordinates.bottom};
    desktop_w_ = desktop_w;
    desktop_h_ = desktop_h;
    last_error.clear();
    // 设备重建后按已保存的模型规格重建 GPU 预处理池（零拷贝）。
    if (gpu_model_size_ > 0) build_gpu_pool();
    return true;
}

// 编译并创建零拷贝 GPU 预处理池：计算着色器 + 常量缓冲 + 3 个共享结构化缓冲（float32 NCHW）。
// 仅在 DXGI 设备可用时成功；失败原因写入 gpu_note_（不回退 GDI，抓屏仍可用 staging 路径）。
bool Capture::Impl::build_gpu_pool() {
    release_gpu_pool();
    gpu_note_.clear();
    if (!dev_ || !ctx_) {
        gpu_note_ = "DXGI device unavailable";
        return false;
    }
    if (feature_level_ < D3D_FEATURE_LEVEL_11_0) {
        gpu_note_ = "D3D11 feature level < 11.0 (compute shader unavailable)";
        return false;
    }
    const int S = gpu_model_size_;
    if (S < 16 || S > 1024) {
        gpu_note_ = "unsupported model input size for GPU preprocess: " + std::to_string(S);
        return false;
    }
    const UINT elems = static_cast<UINT>(3ull * static_cast<unsigned long long>(S) *
                                         static_cast<unsigned long long>(S));
    const UINT bytes = elems * static_cast<UINT>(sizeof(float));

    HRESULT hr = S_OK;
    if (!gpu_cs_) {
        ComPtr<ID3DBlob> blob;
        ComPtr<ID3DBlob> err;
        hr = D3DCompile(kGpuPreprocessShader, std::strlen(kGpuPreprocessShader), "gpu_preprocess",
                        nullptr, nullptr, "main", "cs_5_0", 0, 0, &blob, &err);
        if (FAILED(hr)) {
            gpu_note_ = "D3DCompile(gpu preprocess) failed";
            if (err) {
                gpu_note_ += ": ";
                gpu_note_.append(static_cast<const char*>(err->GetBufferPointer()),
                                 err->GetBufferSize());
            }
            return false;
        }
        hr = dev_->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr,
                                       &gpu_cs_);
        if (FAILED(hr)) {
            gpu_note_ = hr_error("CreateComputeShader", hr);
            return false;
        }
    }
    if (!gpu_cb_) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = 64;
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        hr = dev_->CreateBuffer(&bd, nullptr, &gpu_cb_);
        if (FAILED(hr)) {
            gpu_note_ = hr_error("CreateBuffer(gpu params)", hr);
            return false;
        }
    }
    if (!gpu_query_) {
        D3D11_QUERY_DESC qd{};
        qd.Query = D3D11_QUERY_EVENT;
        hr = dev_->CreateQuery(&qd, &gpu_query_);
        if (FAILED(hr)) {
            gpu_note_ = hr_error("CreateQuery(gpu preprocess)", hr);
            return false;
        }
    }

    for (int i = 0; i < kMaxGpuSlots; ++i) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = bytes;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(float);
        hr = dev_->CreateBuffer(&bd, nullptr, &gpu_buffers_[static_cast<std::size_t>(i)]);
        if (FAILED(hr)) {
            gpu_note_ = hr_error("CreateBuffer(gpu shared)", hr);
            release_gpu_pool();
            return false;
        }
        ComPtr<IDXGIResource> res;
        hr = gpu_buffers_[static_cast<std::size_t>(i)].As(&res);
        if (SUCCEEDED(hr)) hr = res->GetSharedHandle(&gpu_handles_[static_cast<std::size_t>(i)]);
        if (FAILED(hr)) {
            gpu_note_ = hr_error("GetSharedHandle(gpu buffer)", hr);
            release_gpu_pool();
            return false;
        }
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_UNKNOWN;
        ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        ud.Buffer.FirstElement = 0;
        ud.Buffer.NumElements = elems;
        ud.Buffer.Flags = 0;
        hr = dev_->CreateUnorderedAccessView(gpu_buffers_[static_cast<std::size_t>(i)].Get(), &ud,
                                             &gpu_uavs_[static_cast<std::size_t>(i)]);
        if (FAILED(hr)) {
            gpu_note_ = hr_error("CreateUnorderedAccessView(gpu buffer)", hr);
            release_gpu_pool();
            return false;
        }
    }

    gpu_pool_ready_ = true;
    gpu_pool_model_size_ = S;
    gpu_pool_input_255_ = gpu_input_255_;
    gpu_pool_buffer_bytes_ = static_cast<int>(bytes);
    ++gpu_pool_generation_;
    return true;
}

// 公共前导：定位窗口/显示器，必要时重建 duplication；计算客户区中心检测区域并映射到桌面纹理。
bool Capture::Impl::make_region_plan(RegionPlan& plan) {
    if (!ensure_window()) return false;
    const HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    if (!dup_ || !ctx_ || monitor != output_monitor_) {
        if (!init_dxgi()) {
            degrade_to_gdi(last_error);
            return false;
        }
    }
    if (mode != Mode::DesktopDuplication || !dup_) return false;

    CaptureRect client{};
    if (!client_rect_on_screen(client)) return false;
    plan.client_w = client.width();
    plan.client_h = client.height();
    const CenterCrop crop = center_region_for_fov(plan.client_w, plan.client_h, fov_radius_px_);
    if (!crop.valid()) return false;
    // 客户区左上角在桌面纹理中的坐标（可能为负/被裁）；用于把区域原点换算成客户区相对坐标。
    plan.client_left_in_tex = client.left - output_rect_.left;
    plan.client_top_in_tex = client.top - output_rect_.top;
    const CaptureRect region_screen{client.left + crop.left, client.top + crop.top,
                                    client.left + crop.left + crop.width,
                                    client.top + crop.top + crop.height};
    plan.region = map_client_to_desktop(region_screen, output_rect_.left, output_rect_.top,
                                        desktop_w_, desktop_h_);
    return !plan.region.empty();
}

// staging 回读路径（零拷贝不可用时的后备）：CopySubresourceRegion 到区域大小 staging，
// non-blocking Map(DO_NOT_WAIT) 轮询（超时 5ms 后退回阻塞 Map），CPU 拷贝到 Frame。
bool Capture::Impl::acquire_dxgi(Frame& out) {
    const Clock::time_point t0 = Clock::now();
    CaptureTimings t{};
    auto finish = [&](bool got) {
        t.got_frame = got;
        t.total_ms = elapsed_ms(t0);
        last_timings = t;
        return got;
    };

    RegionPlan plan;
    if (!make_region_plan(plan)) {
        last_timings = CaptureTimings{};
        if (mode == Mode::PrintWindow) return acquire_gdi(out);
        last_timings.total_ms = elapsed_ms(t0);
        return false;
    }

    const int w = plan.region.width();
    const int h = plan.region.height();
    HRESULT hr = S_OK;
    // staging 按中心检测区域大小创建，区域尺寸变化（FOV 调整/客户区变化/窗口移动）时重建。
    if (!staging_ || staging_w_ != w || staging_h_ != h) {
        staging_.Reset();
        staging_w_ = 0;
        staging_h_ = 0;
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(w);
        desc.Height = static_cast<UINT>(h);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        hr = dev_->CreateTexture2D(&desc, nullptr, &staging_);
        if (FAILED(hr)) {
            last_error = hr_error("CreateTexture2D(staging)", hr);
            return finish(false);
        }
        staging_w_ = w;
        staging_h_ = h;
    }

    DXGI_OUTDUPL_FRAME_INFO info{};
    ComPtr<IDXGIResource> resource;
    const Clock::time_point w0 = Clock::now();
    hr = dup_->AcquireNextFrame(timeout_ms, &info, &resource);
    t.frame_wait_ms = elapsed_ms(w0);
    ++t.attempts;
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) {
        ++t.timeouts;
        return finish(false);
    }
    if (FAILED(hr)) {
        const std::string reason = hr_error("AcquireNextFrame", hr);
        if (hr == DXGI_ERROR_ACCESS_LOST) {
            // 桌面切换/锁屏/显示模式变化后 duplication 失效，必须重建。重建失败则回退 GDI。
            if (!init_dxgi()) {
                const std::string why = last_error;
                degrade_to_gdi(reason + "; " + why);
            }
        } else {
            // 设备移除/驱动重置等：先尝试重建一次；仍失败则永久回退到 PrintWindow。
            if (init_dxgi()) {
                last_error = reason;
            } else {
                const std::string why = last_error;
                degrade_to_gdi(reason + "; " + why);
            }
        }
        return finish(false);
    }

    // 拿到帧后无论从哪条路径返回都必须 ReleaseFrame，否则下一次 AcquireNextFrame
    // 会因上一帧未释放而失败。
    struct FrameGuard {
        IDXGIOutputDuplication* dup;
        ~FrameGuard() {
            if (dup) dup->ReleaseFrame();
        }
    } guard{dup_.Get()};

    if (info.LastPresentTime.QuadPart == 0) {
        // 仅有光标移动/无新的桌面图像：当作没有新帧，不重复处理旧图像。
        ++t.cursor_only;
        return finish(false);
    }

    ComPtr<ID3D11Texture2D> desktop_texture;
    hr = resource.As(&desktop_texture);
    if (FAILED(hr)) {
        last_error = hr_error("QueryInterface(ID3D11Texture2D)", hr);
        return finish(false);
    }

    D3D11_BOX box{};
    box.left = static_cast<UINT>(plan.region.left);
    box.top = static_cast<UINT>(plan.region.top);
    box.front = 0;
    box.right = static_cast<UINT>(plan.region.right);  // 右/下为开区间，与 D3D11_BOX 约定一致
    box.bottom = static_cast<UINT>(plan.region.bottom);
    box.back = 1;
    {
        const Clock::time_point c0 = Clock::now();
        ctx_->CopySubresourceRegion(staging_.Get(), 0, 0, 0, 0, desktop_texture.Get(), 0, &box);
        t.gpu_copy_ms = elapsed_ms(c0);
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    {
        const Clock::time_point m0 = Clock::now();
        // 先非阻塞 Map(DO_NOT_WAIT) 轮询（GPU 拷贝通常在几十 µs 内完成），5ms 后退回阻塞 Map。
        constexpr auto kNonBlockingRead =
            static_cast<D3D11_MAP>(static_cast<UINT>(D3D11_MAP_READ) |
                                   static_cast<UINT>(D3D11_MAP_FLAG_DO_NOT_WAIT));
        hr = ctx_->Map(staging_.Get(), 0, kNonBlockingRead, 0, &mapped);
        while (hr == DXGI_ERROR_WAS_STILL_DRAWING && elapsed_ms(m0) <= 5.0) {
            SwitchToThread();
            hr = ctx_->Map(staging_.Get(), 0, kNonBlockingRead, 0, &mapped);
        }
        if (hr == E_INVALIDARG || hr == DXGI_ERROR_WAS_STILL_DRAWING) {
            // 部分驱动不支持 staging 上的 DO_NOT_WAIT（返回 E_INVALIDARG）或轮询超时：退回阻塞 Map。
            hr = ctx_->Map(staging_.Get(), 0, D3D11_MAP_READ, 0, &mapped);
        }
        t.map_wait_ms = elapsed_ms(m0);
    }
    if (FAILED(hr)) {
        last_error = hr_error("ID3D11DeviceContext::Map", hr);
        return finish(false);
    }
    // 子矩形已被拷到区域大小 staging 的 (0,0)；RowPitch 可能带对齐填充，按需逐行或整块拷贝。
    const Clock::time_point p0 = Clock::now();
    const bool ok = crop_bgra(static_cast<const std::uint8_t*>(mapped.pData), w, h,
                              static_cast<int>(mapped.RowPitch), CaptureRect{0, 0, w, h}, out);
    t.memcpy_ms = elapsed_ms(p0);
    if (ok) {
        // 区域相对完整客户区的偏移（客户区部分移出显示器时仍正确）；屏幕坐标由此映射。
        out.origin_x = plan.region.left - plan.client_left_in_tex;
        out.origin_y = plan.region.top - plan.client_top_in_tex;
        out.client_width = plan.client_w;
        out.client_height = plan.client_h;
    }
    ctx_->Unmap(staging_.Get(), 0);
    return finish(ok);
}

// 可选一次性自检（_scratch/gpu_verify.on 存在，或环境变量 APEX_GPU_VERIFY=1）：
// 在同一帧上把 GPU compute 写出的 NCHW 缓冲回读，与 CPU 参考预处理逐元素比较，结果追加到
// _scratch/gpu_verify.log。仅用于验证 GPU 预处理/绑定正确性，每个进程最多执行一次，正常路径零开销。
void Capture::Impl::verify_gpu_preprocess(ID3D11Texture2D* desktop, const CaptureRect& region, int w,
                                          int h, int slot, const Letterbox& lb) {
    gpu_verify_state_ = 1;
    const int S = gpu_pool_model_size_;
    const std::size_t plane = static_cast<std::size_t>(S) * static_cast<std::size_t>(S);
    const std::size_t elems = 3u * plane;
    const std::size_t bytes = elems * sizeof(float);
    std::string line = "gpu_verify: region=" + std::to_string(w) + "x" + std::to_string(h) +
                       " model=" + std::to_string(S) + " input_255=" +
                       (gpu_pool_input_255_ ? "1" : "0") + " resized=" +
                       std::to_string(lb.resized_w) + "x" + std::to_string(lb.resized_h);
    try {
        HRESULT hr = S_OK;
        // 1) GPU 输出缓冲 → staging buffer → Map。
        D3D11_BUFFER_DESC sbd{};
        sbd.ByteWidth = static_cast<UINT>(bytes);
        sbd.Usage = D3D11_USAGE_STAGING;
        sbd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Buffer> sbuf;
        hr = dev_->CreateBuffer(&sbd, nullptr, &sbuf);
        if (FAILED(hr)) throw std::runtime_error("staging buffer create failed");
        ctx_->CopyResource(sbuf.Get(), gpu_buffers_[static_cast<std::size_t>(slot)].Get());

        // 2) 同一帧的桌面区域 → staging texture → Map（CPU 参考输入）。
        D3D11_TEXTURE2D_DESC td{};
        td.Width = static_cast<UINT>(w);
        td.Height = static_cast<UINT>(h);
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_STAGING;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> stex;
        hr = dev_->CreateTexture2D(&td, nullptr, &stex);
        if (FAILED(hr)) throw std::runtime_error("staging texture create failed");
        D3D11_BOX box{};
        box.left = static_cast<UINT>(region.left);
        box.top = static_cast<UINT>(region.top);
        box.right = static_cast<UINT>(region.right);
        box.bottom = static_cast<UINT>(region.bottom);
        box.back = 1;
        ctx_->CopySubresourceRegion(stex.Get(), 0, 0, 0, 0, desktop, 0, &box);

        D3D11_MAPPED_SUBRESOURCE bm{};
        hr = ctx_->Map(sbuf.Get(), 0, D3D11_MAP_READ, 0, &bm);
        if (FAILED(hr)) throw std::runtime_error("staging buffer map failed");
        D3D11_MAPPED_SUBRESOURCE sm{};
        hr = ctx_->Map(stex.Get(), 0, D3D11_MAP_READ, 0, &sm);
        if (FAILED(hr)) {
            ctx_->Unmap(sbuf.Get(), 0);
            throw std::runtime_error("staging texture map failed");
        }

        // 3) CPU 参考：与 inference.cpp 的预处理同公式（双线性中心对齐、边缘 clamp、letterbox 114）。
        const float scale = gpu_pool_input_255_ ? 1.0f : (1.0f / 255.0f);
        const float pad_val = 114.0f * scale;
        std::vector<float> ref(elems, pad_val);
        const std::uint8_t* src = static_cast<const std::uint8_t*>(sm.pData);
        for (int dy = 0; dy < lb.resized_h; ++dy) {
            const float sy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(h) /
                                 static_cast<float>(lb.resized_h) - 0.5f;
            const float csy = std::clamp(sy, 0.0f, static_cast<float>(h - 1));
            const int iy0 = std::clamp(static_cast<int>(std::floor(csy)), 0, h - 1);
            const int iy1 = std::min(iy0 + 1, h - 1);
            const float wy = std::clamp(csy - static_cast<float>(iy0), 0.0f, 1.0f);
            for (int dx = 0; dx < lb.resized_w; ++dx) {
                const float sx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(w) /
                                     static_cast<float>(lb.resized_w) - 0.5f;
                const float csx = std::clamp(sx, 0.0f, static_cast<float>(w - 1));
                const int ix0 = std::clamp(static_cast<int>(std::floor(csx)), 0, w - 1);
                const int ix1 = std::min(ix0 + 1, w - 1);
                const float wx = std::clamp(csx - static_cast<float>(ix0), 0.0f, 1.0f);
                const std::uint8_t* p00 =
                    src + static_cast<std::size_t>(iy0) * sm.RowPitch + static_cast<std::size_t>(ix0) * 4;
                const std::uint8_t* p10 =
                    src + static_cast<std::size_t>(iy0) * sm.RowPitch + static_cast<std::size_t>(ix1) * 4;
                const std::uint8_t* p01 =
                    src + static_cast<std::size_t>(iy1) * sm.RowPitch + static_cast<std::size_t>(ix0) * 4;
                const std::uint8_t* p11 =
                    src + static_cast<std::size_t>(iy1) * sm.RowPitch + static_cast<std::size_t>(ix1) * 4;
                const float w00 = (1.0f - wx) * (1.0f - wy);
                const float w10 = wx * (1.0f - wy);
                const float w01 = (1.0f - wx) * wy;
                const float w11 = wx * wy;
                const float b = static_cast<float>(p00[0]) * w00 + static_cast<float>(p10[0]) * w10 +
                                static_cast<float>(p01[0]) * w01 + static_cast<float>(p11[0]) * w11;
                const float g = static_cast<float>(p00[1]) * w00 + static_cast<float>(p10[1]) * w10 +
                                static_cast<float>(p01[1]) * w01 + static_cast<float>(p11[1]) * w11;
                const float r = static_cast<float>(p00[2]) * w00 + static_cast<float>(p10[2]) * w10 +
                                static_cast<float>(p01[2]) * w01 + static_cast<float>(p11[2]) * w11;
                const std::size_t o = static_cast<std::size_t>(lb.pad_y + dy) *
                                          static_cast<std::size_t>(S) +
                                      static_cast<std::size_t>(lb.pad_x + dx);
                ref[o] = r * scale;
                ref[plane + o] = g * scale;
                ref[2u * plane + o] = b * scale;
            }
        }

        // 4) 逐元素比较。
        const float* got = static_cast<const float*>(bm.pData);
        double max_diff = 0.0;
        double sum_abs = 0.0;
        std::size_t n_gt = 0;
        std::size_t worst = 0;
        for (std::size_t i = 0; i < elems; ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            sum_abs += d;
            if (d > max_diff) {
                max_diff = d;
                worst = i;
            }
            if (d > 1e-4) ++n_gt;
        }
        const double mean_abs = sum_abs / static_cast<double>(elems);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      " max_abs_diff=%.8f mean_abs_diff=%.10f count_gt_1e-4=%zu worst_index=%zu "
                      "gpu=%.6f cpu=%.6f",
                      max_diff, mean_abs, n_gt, worst, static_cast<double>(got[worst]),
                      static_cast<double>(ref[worst]));
        line += buf;
        line += max_diff <= 1e-3 ? " result=PASS" : " result=FAIL";
        ctx_->Unmap(stex.Get(), 0);
        ctx_->Unmap(sbuf.Get(), 0);
    } catch (const std::exception& e) {
        line += std::string(" error=") + e.what() + " result=ERROR";
    }
    std::error_code ec;
    const std::filesystem::path log_path =
        repo_root_from_file() / "_scratch" / "gpu_verify.log";
    if (FILE* f = _wfopen(log_path.c_str(), L"ab")) {
        std::fputs(line.c_str(), f);
        std::fputc('\n', f);
        std::fclose(f);
    }
}

// 零拷贝抓帧：AcquireNextFrame 的桌面纹理直接作为 SRV → D3D11 compute（裁切/缩放/归一化）→
// 共享结构化缓冲槽位；不经过 staging Map / CPU memcpy。调用方需保证该槽位未被推理侧占用。
bool Capture::Impl::acquire_gpu_impl(int slot, GpuFrame& out) {
    const Clock::time_point t0 = Clock::now();
    CaptureTimings t{};
    auto finish = [&](bool got) {
        t.got_frame = got;
        t.total_ms = elapsed_ms(t0);
        last_timings = t;
        return got;
    };
    if (slot < 0 || slot >= kMaxGpuSlots || !gpu_pool_ready_ ||
        !gpu_uavs_[static_cast<std::size_t>(slot)]) {
        last_timings = t;
        last_timings.total_ms = elapsed_ms(t0);
        return false;
    }

    RegionPlan plan;
    if (!make_region_plan(plan)) {
        last_timings = t;
        last_timings.total_ms = elapsed_ms(t0);
        return false;
    }
    if (mode != Mode::DesktopDuplication || !dup_ || !gpu_pool_ready_) {
        last_timings = t;
        last_timings.total_ms = elapsed_ms(t0);
        return false;
    }

    DXGI_OUTDUPL_FRAME_INFO info{};
    ComPtr<IDXGIResource> resource;
    const Clock::time_point w0 = Clock::now();
    HRESULT hr = dup_->AcquireNextFrame(timeout_ms, &info, &resource);
    t.frame_wait_ms = elapsed_ms(w0);
    ++t.attempts;
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) {
        ++t.timeouts;
        return finish(false);
    }
    if (FAILED(hr)) {
        const std::string reason = hr_error("AcquireNextFrame", hr);
        if (hr == DXGI_ERROR_ACCESS_LOST) {
            if (!init_dxgi()) {
                const std::string why = last_error;
                degrade_to_gdi(reason + "; " + why);
            }
        } else {
            if (init_dxgi()) {
                last_error = reason;
            } else {
                const std::string why = last_error;
                degrade_to_gdi(reason + "; " + why);
            }
        }
        return finish(false);
    }
    struct FrameGuard {
        IDXGIOutputDuplication* dup;
        ~FrameGuard() {
            if (dup) dup->ReleaseFrame();
        }
    } guard{dup_.Get()};

    if (info.LastPresentTime.QuadPart == 0) {
        ++t.cursor_only;
        return finish(false);
    }

    ComPtr<ID3D11Texture2D> desktop_texture;
    hr = resource.As(&desktop_texture);
    if (FAILED(hr)) {
        last_error = hr_error("QueryInterface(ID3D11Texture2D)", hr);
        return finish(false);
    }

    const int w = plan.region.width();
    const int h = plan.region.height();
    const Letterbox lb = make_letterbox(w, h, gpu_pool_model_size_);
    if (!lb.valid()) return finish(false);

    const Clock::time_point g0 = Clock::now();
    ComPtr<ID3D11ShaderResourceView> srv;
    hr = dev_->CreateShaderResourceView(desktop_texture.Get(), nullptr, &srv);
    if (FAILED(hr)) {
        last_error = hr_error("CreateShaderResourceView(duplication)", hr);
        return finish(false);
    }
    GpuParams p{};
    p.region_left = static_cast<UINT>(plan.region.left);
    p.region_top = static_cast<UINT>(plan.region.top);
    p.region_w = static_cast<UINT>(w);
    p.region_h = static_cast<UINT>(h);
    p.resized_w = static_cast<UINT>(lb.resized_w);
    p.resized_h = static_cast<UINT>(lb.resized_h);
    p.pad_x = static_cast<UINT>(lb.pad_x);
    p.pad_y = static_cast<UINT>(lb.pad_y);
    p.model_size = static_cast<UINT>(gpu_pool_model_size_);
    // SRV 采样 BGRA8 UNORM 已归一化到 0..1：input_255=false 直接用；true 时乘回 255。
    p.out_scale = gpu_pool_input_255_ ? 255.0f : 1.0f;
    p.pad_value = gpu_pool_input_255_ ? 114.0f : (114.0f / 255.0f);

    D3D11_MAPPED_SUBRESOURCE cb{};
    hr = ctx_->Map(gpu_cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &cb);
    if (FAILED(hr)) {
        last_error = hr_error("Map(gpu params)", hr);
        return finish(false);
    }
    std::memcpy(cb.pData, &p, sizeof(p));
    ctx_->Unmap(gpu_cb_.Get(), 0);

    ID3D11Buffer* cbs[1] = {gpu_cb_.Get()};
    ID3D11ShaderResourceView* srvs[1] = {srv.Get()};
    ID3D11UnorderedAccessView* uavs[1] = {gpu_uavs_[static_cast<std::size_t>(slot)].Get()};
    ctx_->CSSetShader(gpu_cs_.Get(), nullptr, 0);
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetShaderResources(0, 1, srvs);
    ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    const UINT total = static_cast<UINT>(gpu_pool_model_size_) *
                       static_cast<UINT>(gpu_pool_model_size_);
    ctx_->Dispatch((total + 63u) / 64u, 1, 1);
    ctx_->End(gpu_query_.Get());
    ID3D11ShaderResourceView* null_srv[1] = {nullptr};
    ID3D11UnorderedAccessView* null_uav[1] = {nullptr};
    ID3D11Buffer* null_cb[1] = {nullptr};
    ctx_->CSSetShaderResources(0, 1, null_srv);
    ctx_->CSSetUnorderedAccessViews(0, 1, null_uav, nullptr);
    ctx_->CSSetConstantBuffers(0, 1, null_cb);

    // 等计算完成：此时帧仍被 Acquire 持有（桌面纹理作为 SRV 正在被读取），完成后才 ReleaseFrame。
    bool done = false;
    const Clock::time_point q0 = Clock::now();
    for (;;) {
        BOOL qdone = FALSE;
        hr = ctx_->GetData(gpu_query_.Get(), &qdone, sizeof(qdone), 0);
        if (hr == S_OK && qdone) {
            done = true;
            break;
        }
        if (FAILED(hr) || elapsed_ms(q0) > 500.0) break;
        SwitchToThread();
    }
    t.gpu_preprocess_ms = elapsed_ms(g0);
    if (!done) {
        last_error = "GPU preprocess event query did not complete";
        return finish(false);
    }
    // 可选一次性自检：逐元素比较 GPU 预处理输出与同一帧的 CPU 参考（默认关闭）。
    if (gpu_verify_state_ == 0) {
        const char* ev = std::getenv("APEX_GPU_VERIFY");
        bool want = ev != nullptr && *ev != '\0' && std::strcmp(ev, "0") != 0;
        if (!want) {
            std::error_code ec;
            want = std::filesystem::exists(repo_root_from_file() / "_scratch" / "gpu_verify.on", ec);
        }
        if (want) {
            verify_gpu_preprocess(desktop_texture.Get(), plan.region, w, h, slot, lb);
        } else {
            gpu_verify_state_ = 1;
        }
    }

    out.width = w;
    out.height = h;
    out.origin_x = plan.region.left - plan.client_left_in_tex;
    out.origin_y = plan.region.top - plan.client_top_in_tex;
    out.client_width = plan.client_w;
    out.client_height = plan.client_h;
    out.slot = slot;
    out.generation = gpu_pool_generation_;
    return finish(true);
}

bool Capture::Impl::acquire_gdi_inner(Frame& out) {
    if (!ensure_window()) return false;

    RECT rc{};
    if (!GetClientRect(hwnd, &rc)) return false;
    const int w = rc.right - rc.left;
    const int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0 || w > 32767 || h > 32767) return false;

    const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u;
    ClientDib dib(w, h);
    if (!dib.ok()) {
        last_error = "CreateDIBSection/CreateCompatibleDC failed";
        return false;
    }

    bool captured = false;
    // 1) PrintWindow：让窗口把客户区画到内存 DC（PW_RENDERFULLCONTENT 适用于 DWM 合成窗口）。
    if (PrintWindow(hwnd, dib.dc(), PW_CLIENTONLY | PW_RENDERFULLCONTENT)) {
        captured = !all_zero(dib.bits(), bytes);
    }
    // 2) 回退 BitBlt：PrintWindow 失败或输出全黑时，从窗口 DC 直接拷贝客户区。
    if (!captured) {
        dib.clear(bytes);
        if (HDC window_dc = GetDC(hwnd)) {
            const BOOL blt = BitBlt(dib.dc(), 0, 0, w, h, window_dc, 0, 0, SRCCOPY | CAPTUREBLT);
            ReleaseDC(hwnd, window_dc);
            if (blt) captured = !all_zero(dib.bits(), bytes);
        }
    }
    if (!captured) {
        last_error = "PrintWindow/BitBlt failed or produced an empty image";
        return false;
    }

    // 32 位 top-down DIB 的行跨度就是 w*4。回退路径需先抓完整客户区（PrintWindow 接口限制），
    // 再在 CPU 侧裁出与其他路径一致的中心检测区域。
    const CenterCrop crop = center_region_for_fov(w, h, fov_radius_px_);
    if (!crop.valid()) return false;
    const CaptureRect crop_rect{crop.left, crop.top, crop.left + crop.width, crop.top + crop.height};
    if (!crop_bgra(dib.bits(), w, h, w * 4, crop_rect, out)) return false;
    out.origin_x = crop.left;
    out.origin_y = crop.top;
    out.client_width = w;
    out.client_height = h;
    return true;
}

// GDI 回退计时包装：无 AcquireNextFrame/GPU 段，全部计入 total（Feed 侧视作 frame_wait）。
bool Capture::Impl::acquire_gdi(Frame& out) {
    const Clock::time_point t0 = Clock::now();
    CaptureTimings t{};
    const bool got = acquire_gdi_inner(out);
    t.got_frame = got;
    t.total_ms = elapsed_ms(t0);
    last_timings = t;
    return got;
}

// 环境诊断（一行）：抓屏模式/超时、显示器刷新率、适配器清单与所用适配器、客户区与窗口状态、
// 抓屏路径、GPU 预处理池状态、D3D 特性级别。按需调用（枚举适配器），抓屏线程约 1 秒一次。
std::string Capture::Impl::environment_text() const {
    auto fmt = [](const char* f, auto... args) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf), f, args...);
        return std::string(buf);
    };
    std::string s;
    s += "capture_mode=";
    s += mode == Mode::DesktopDuplication ? "DXGI Desktop Duplication"
                                          : (mode == Mode::PrintWindow ? "PrintWindow（回退）" : "未初始化");
    s += fmt(" | acquire_timeout_ms=%u", timeout_ms);
    if (mode == Mode::DesktopDuplication && desktop_w_ > 0) {
        s += fmt(" | display=%s %dx%d@%dHz at (%d,%d)", output_device_name_.c_str(), desktop_w_,
                 desktop_h_, refresh_hz_, output_rect_.left, output_rect_.top);
        s += fmt(" | adapter_used=#%d %s [%s, %lluMB, luid=%08X:%08X, output#%d]",
                 adapter_index_, adapter_name_.c_str(), adapter_kind_.c_str(),
                 static_cast<unsigned long long>(adapter_dedicated_ / (1024ull * 1024ull)),
                 static_cast<unsigned>(adapter_luid_ >> 32),
                 static_cast<unsigned>(adapter_luid_ & 0xFFFFFFFFull), output_index_);
    } else {
        s += " | display=- | adapter_used=-";
    }

    // 客户区尺寸/位置 + 窗口状态（窗口化 / 无边框窗口 / 全屏覆盖显示器）。
    CaptureRect client{};
    const bool have_client = hwnd && IsWindow(hwnd) && client_rect_on_screen(client);
    if (have_client) {
        s += fmt(" | client=%dx%d screen=(%d,%d)-(%d,%d)", client.width(), client.height(),
                 client.left, client.top, client.right, client.bottom);
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);
        const HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        const bool have_mon = mon && GetMonitorInfoW(mon, &mi);
        const LONG style = GetWindowLongW(hwnd, GWL_STYLE);
        const bool borderless = (style & WS_POPUP) != 0 && (style & WS_CAPTION) != WS_CAPTION;
        bool covers = false;
        if (have_mon) {
            covers = client.left <= mi.rcMonitor.left && client.top <= mi.rcMonitor.top &&
                     client.right >= mi.rcMonitor.right && client.bottom >= mi.rcMonitor.bottom;
        }
        const char* wstate = covers ? (borderless ? "全屏（无边框，覆盖显示器）" : "全屏（覆盖显示器）")
                             : borderless ? "无边框窗口"
                                          : "窗口化";
        s += fmt(" window=%s", wstate);
        if (mode == Mode::DesktopDuplication && desktop_w_ > 0) {
            const CenterCrop crop = center_region_for_fov(client.width(), client.height(), fov_radius_px_);
            if (crop.valid()) {
                const CaptureRect region_screen{client.left + crop.left, client.top + crop.top,
                                                client.left + crop.left + crop.width,
                                                client.top + crop.top + crop.height};
                const CaptureRect region = map_client_to_desktop(region_screen, output_rect_.left,
                                                                 output_rect_.top, desktop_w_, desktop_h_);
                if (!region.empty()) {
                    s += fmt(" | region=%dx%d@%d,%d", region.width(), region.height(), region.left,
                             region.top);
                }
            }
        }
    } else {
        s += " | client=- window=-";
    }

    s += " | capture_path=";
    if (mode == Mode::DesktopDuplication) {
        s += gpu_pool_ready_ ? "zero-copy(D3D11 compute -> shared buffer -> DML)"
                             : "staging(CopySubresourceRegion+Map+memcpy)";
    } else if (mode == Mode::PrintWindow) {
        s += "gdi(PrintWindow/BitBlt)";
    } else {
        s += "-";
    }
    if (mode == Mode::DesktopDuplication) {
        if (gpu_pool_ready_) {
            s += fmt(" | gpu_pool=ready model=%d input_255=%d gen=%llu slots=%d",
                     gpu_pool_model_size_, gpu_pool_input_255_ ? 1 : 0,
                     static_cast<unsigned long long>(gpu_pool_generation_), kMaxGpuSlots);
        } else {
            s += " | gpu_pool=off";
            if (!gpu_note_.empty()) s += " (" + gpu_note_ + ")";
        }
    }
    if (mode == Mode::PrintWindow && !last_error.empty()) s += " | fallback_reason=" + last_error;

    // 全部 DXGI 适配器（标注独显/核显/软件）；混合显卡机器可据此确认 duplication 用了哪个适配器。
    s += " | adapters=";
    ComPtr<IDXGIFactory1> factory;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        bool first = true;
        for (UINT i = 0; i < 32u; ++i) {
            ComPtr<IDXGIAdapter1> a;
            if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
            if (!a) break;
            DXGI_ADAPTER_DESC1 d{};
            if (FAILED(a->GetDesc1(&d))) continue;
            if (!first) s += "; ";
            first = false;
            s += fmt("#%u %s [%s, %lluMB]", i, wide_to_utf8(d.Description).c_str(),
                     adapter_kind_text(d).c_str(),
                     static_cast<unsigned long long>(d.DedicatedVideoMemory / (1024ull * 1024ull)));
        }
    }
    if (feature_level_ != 0) {
        const char* fl = feature_level_ >= D3D_FEATURE_LEVEL_11_1 ? "11.1"
                         : feature_level_ >= D3D_FEATURE_LEVEL_11_0 ? "11.0"
                         : feature_level_ >= D3D_FEATURE_LEVEL_10_1 ? "10.1"
                                                                    : "10.0";
        s += fmt(" | feature_level=%s", fl);
    }
    return s;
}

// ---- Capture 公有接口 ----

Capture::Capture() : impl_(std::make_unique<Impl>()) {}
Capture::~Capture() = default;

bool Capture::init(HWND hwnd, unsigned timeout_ms) {
    shutdown();
    impl_->timeout_ms = timeout_ms;
    if (!IsWindow(hwnd)) hwnd = find_apex_window();
    if (!IsWindow(hwnd)) {
        impl_->last_error = "Apex window not found";
        return false;
    }
    impl_->hwnd = hwnd;

    if (impl_->init_dxgi()) {
        impl_->mode = Mode::DesktopDuplication;
        return true;
    }

    // DXGI 不可用：保留失败原因，回退到 PrintWindow + BitBlt。
    const std::string reason = impl_->last_error;
    impl_->release_dxgi();
    impl_->mode = Mode::PrintWindow;
    impl_->last_error = reason.empty() ? "DXGI unavailable; falling back to PrintWindow" : reason;
    return true;
}

bool Capture::acquire(Frame& out) {
    if (impl_->mode == Mode::None || !impl_->hwnd) return false;
    if (impl_->mode == Mode::DesktopDuplication) return impl_->acquire_dxgi(out);
    return impl_->acquire_gdi(out);
}

bool Capture::prepare_gpu_input(int model_size, bool input_255) {
    if (!impl_) return false;
    if (model_size <= 0) {
        impl_->gpu_model_size_ = 0;
        impl_->gpu_input_255_ = false;
        impl_->release_gpu_pool();
        return false;
    }
    impl_->gpu_model_size_ = model_size;
    impl_->gpu_input_255_ = input_255;
    if (impl_->mode != Mode::DesktopDuplication || !impl_->dev_) {
        impl_->release_gpu_pool();
        return false;
    }
    if (impl_->gpu_pool_ready_ && impl_->gpu_pool_model_size_ == model_size &&
        impl_->gpu_pool_input_255_ == input_255) {
        return true;
    }
    return impl_->build_gpu_pool();
}

GpuInputPool Capture::gpu_pool() const noexcept {
    GpuInputPool out;
    if (!impl_ || impl_->mode != Mode::DesktopDuplication || !impl_->gpu_pool_ready_) return out;
    out.ready = true;
    out.generation = impl_->gpu_pool_generation_;
    out.adapter_luid = impl_->adapter_luid_;
    out.model_size = impl_->gpu_pool_model_size_;
    out.input_255 = impl_->gpu_pool_input_255_;
    out.slot_count = kMaxGpuSlots;
    out.buffer_bytes = impl_->gpu_pool_buffer_bytes_;
    out.handles = impl_->gpu_handles_;
    return out;
}

CaptureGpuHost Capture::gpu_host() const noexcept {
    CaptureGpuHost out;
    if (!impl_) return out;
    if (impl_->mode == Mode::DesktopDuplication && impl_->dev_ && impl_->adapter_luid_ != 0) {
        out.dxgi_ready = true;
        out.adapter_luid = impl_->adapter_luid_;
        out.adapter_index = impl_->adapter_index_;
    }
    return out;
}

bool Capture::acquire_gpu(int slot, GpuFrame& out) {
    if (!impl_ || impl_->mode != Mode::DesktopDuplication) return false;
    return impl_->acquire_gpu_impl(slot, out);
}

const CaptureTimings& Capture::last_timings() const noexcept {
    static const CaptureTimings kEmpty;
    return impl_ ? impl_->last_timings : kEmpty;
}

std::string Capture::environment() const {
    return impl_ ? impl_->environment_text() : std::string();
}

void Capture::shutdown() {
    if (impl_) impl_->release_all();
}

bool Capture::initialized() const noexcept {
    return impl_ && impl_->mode != Mode::None && impl_->hwnd != nullptr;
}

Capture::Mode Capture::mode() const noexcept {
    return impl_ ? impl_->mode : Mode::None;
}

bool Capture::using_fallback() const noexcept {
    return mode() == Mode::PrintWindow;
}

HWND Capture::window() const noexcept {
    return impl_ ? impl_->hwnd : nullptr;
}

void Capture::set_fov_radius(float fov_radius_px) noexcept {
    if (impl_) impl_->fov_radius_px_ = sanitize_fov(fov_radius_px);
}

float Capture::fov_radius_px() const noexcept {
    return impl_ ? impl_->fov_radius_px_ : 200.0f;
}

const std::string& Capture::last_error() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->last_error : kEmpty;
}

}  // namespace apex
