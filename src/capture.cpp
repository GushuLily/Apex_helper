#include "capture.hpp"

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#ifndef PW_RENDERFULLCONTENT
#define PW_RENDERFULLCONTENT 0x00000002
#endif

using Microsoft::WRL::ComPtr;

namespace apex {
namespace {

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
    UINT timeout_ms = 16;
    Mode mode = Mode::None;
    std::string last_error;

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

    bool init_dxgi();
    void release_dxgi();
    void release_all();
    bool ensure_window();
    bool client_rect_on_screen(CaptureRect& out) const;
    bool acquire_dxgi(Frame& out);
    bool acquire_gdi(Frame& out);
    // DXGI 无法继续使用时切到 PrintWindow 回退，并记录原因。
    void degrade_to_gdi(const std::string& reason);
};

void Capture::Impl::release_dxgi() {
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
}

void Capture::Impl::release_all() {
    release_dxgi();
    hwnd = nullptr;
    mode = Mode::None;
    last_error.clear();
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
            output_desc = desc;
            break;
        }
    }
    if (!adapter) {
        last_error = "No DXGI output matches the monitor of the Apex window";
        return false;
    }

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
    output_monitor_ = MonitorFromRect(&output_desc.DesktopCoordinates, MONITOR_DEFAULTTONEAREST);
    output_rect_ = CaptureRect{output_desc.DesktopCoordinates.left,
                               output_desc.DesktopCoordinates.top,
                               output_desc.DesktopCoordinates.right,
                               output_desc.DesktopCoordinates.bottom};
    desktop_w_ = desktop_w;
    desktop_h_ = desktop_h;
    last_error.clear();
    return true;
}

bool Capture::Impl::acquire_dxgi(Frame& out) {
    if (!ensure_window()) return false;

    // 窗口被拖到另一块显示器（或句柄已更换）：重建 duplication，匹配新的显示器。
    const HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    if (!dup_ || !staging_ || !ctx_ || monitor != output_monitor_) {
        if (!init_dxgi()) {
            const std::string why = last_error;
            degrade_to_gdi(why);
            return acquire_gdi(out);
        }
    }

    CaptureRect client{};
    if (!client_rect_on_screen(client)) return false;
    const int client_w = client.width();
    const int client_h = client.height();
    const CenterCrop crop = center_region_for_fov(client_w, client_h, fov_radius_px_);
    if (!crop.valid()) return false;
    // 客户区左上角在桌面纹理中的坐标（可能为负/被裁）；用于把区域原点换算成客户区相对坐标。
    const int client_left_in_tex = client.left - output_rect_.left;
    const int client_top_in_tex = client.top - output_rect_.top;
    const CaptureRect region_screen{client.left + crop.left, client.top + crop.top,
                                    client.left + crop.left + crop.width,
                                    client.top + crop.top + crop.height};
    const CaptureRect region = map_client_to_desktop(region_screen, output_rect_.left,
                                                     output_rect_.top, desktop_w_, desktop_h_);
    if (region.empty()) return false;

    DXGI_OUTDUPL_FRAME_INFO info{};
    ComPtr<IDXGIResource> resource;
    HRESULT hr = dup_->AcquireNextFrame(timeout_ms, &info, &resource);
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) {
        // 超时：本轮没有新帧，直接丢帧返回。调用方下一轮再试。
        return false;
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
        return false;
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
        return false;
    }

    ComPtr<ID3D11Texture2D> desktop_texture;
    hr = resource.As(&desktop_texture);
    if (FAILED(hr)) {
        last_error = hr_error("QueryInterface(ID3D11Texture2D)", hr);
        return false;
    }

    const int w = region.width();
    const int h = region.height();
    if (w <= 0 || h <= 0) return false;
    // staging 按中心检测区域大小创建，区域尺寸变化（FOV 调整/客户区变化/窗口移动）时重建。
    // 回读只 Map 区域大小（约 544² 而非 2560×1440），CPU 侧仅一次紧密行拷贝。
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
            return false;
        }
        staging_w_ = w;
        staging_h_ = h;
    }

    D3D11_BOX box{};
    box.left = static_cast<UINT>(region.left);
    box.top = static_cast<UINT>(region.top);
    box.front = 0;
    box.right = static_cast<UINT>(region.right);  // 右/下为开区间，与 D3D11_BOX 约定一致
    box.bottom = static_cast<UINT>(region.bottom);
    box.back = 1;
    ctx_->CopySubresourceRegion(staging_.Get(), 0, 0, 0, 0, desktop_texture.Get(), 0, &box);

    D3D11_MAPPED_SUBRESOURCE mapped{};
    hr = ctx_->Map(staging_.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) {
        last_error = hr_error("ID3D11DeviceContext::Map", hr);
        return false;
    }
    // 子矩形已被拷到区域大小 staging 的 (0,0)；RowPitch 可能带对齐填充，按需逐行或整块拷贝。
    const bool ok = crop_bgra(static_cast<const std::uint8_t*>(mapped.pData), w, h,
                              static_cast<int>(mapped.RowPitch), CaptureRect{0, 0, w, h}, out);
    if (ok) {
        // 区域相对完整客户区的偏移（客户区部分移出显示器时仍正确）；屏幕坐标由此映射。
        out.origin_x = region.left - client_left_in_tex;
        out.origin_y = region.top - client_top_in_tex;
        out.client_width = client_w;
        out.client_height = client_h;
    }
    ctx_->Unmap(staging_.Get(), 0);
    return ok;
}

bool Capture::Impl::acquire_gdi(Frame& out) {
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
