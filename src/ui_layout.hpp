#pragma once
// 叠加层窗口几何的纯逻辑（不依赖 Win32 / ImGui，便于单测）。
//   1080p@150%/200% 等场景下，窗口尺寸 = 基准尺寸 × DPI 倍率 × 界面缩放；
//   若超过当前显示器工作区，则按比例整体收缩（字体/样式使用同一个收缩后的倍率），
//   随后把窗口位置 clamp 到工作区，避免窗口（尤其标题栏/关闭按钮）落到屏幕外。
#include <algorithm>
#include <cmath>

namespace ui_layout {

struct Rect {
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;

    int width() const noexcept { return right > left ? right - left : 0; }
    int height() const noexcept { return bottom > top ? bottom - top : 0; }
};

struct Placement {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct FitResult {
    float scale = 1.0f;   // 实际使用的物理倍率（DPI × 有效界面缩放）
    int width = 0;
    int height = 0;
    bool shrunk = false;  // 因工作区不足而收缩（scale < 期望倍率）
};

// 按工作区适配窗口尺寸：期望倍率 desired_scale（= dpi_scale × ui_scale）换算出的窗口
//   w = round(base_width × desired_scale)、h = round(base_height × desired_scale)
// 若 w/h 超过工作区，则把倍率按 min(work_w/base_w, work_h/base_h) 等比例缩小（宽高比不变），
// 并用同一倍率绘制字体/样式。工作区非法（<=0）时不做限制，仅按期望倍率。
inline FitResult fit_to_work_area(float desired_scale, int base_width, int base_height,
                                  int work_width, int work_height) noexcept {
    FitResult out{};
    if (!(desired_scale > 0.0f) || !std::isfinite(desired_scale)) desired_scale = 1.0f;
    if (base_width <= 0 || base_height <= 0) {
        out.scale = desired_scale;
        return out;
    }
    if (work_width <= 0 || work_height <= 0) {
        out.scale = desired_scale;
        out.width = static_cast<int>(std::lround(static_cast<double>(base_width) * desired_scale));
        out.height = static_cast<int>(std::lround(static_cast<double>(base_height) * desired_scale));
        return out;
    }
    const double max_scale = std::min(static_cast<double>(work_width) / base_width,
                                      static_cast<double>(work_height) / base_height);
    double scale = std::min(static_cast<double>(desired_scale), max_scale);
    if (!(scale > 0.0) || !std::isfinite(scale)) scale = 0.0;
    int w = static_cast<int>(std::lround(static_cast<double>(base_width) * scale));
    int h = static_cast<int>(std::lround(static_cast<double>(base_height) * scale));
    w = std::clamp(w, 1, work_width);
    h = std::clamp(h, 1, work_height);
    out.scale = static_cast<float>(scale);
    out.width = w;
    out.height = h;
    out.shrunk = scale + 1e-6 < static_cast<double>(desired_scale);
    return out;
}

// 把窗口位置 clamp 到工作区：宽/高不超过工作区时完整可见；超过时贴齐工作区左上角
// （尺寸本身应由 fit_to_work_area 收缩，这里只兜底）。工作区非法时原样返回。
inline Placement place_in_work_area(int x, int y, int width, int height,
                                    const Rect& work) noexcept {
    Placement out{x, y, width, height};
    if (work.width() <= 0 || work.height() <= 0) return out;
    if (width >= work.width()) {
        out.x = work.left;
    } else {
        out.x = std::clamp(x, work.left, work.right - width);
    }
    if (height >= work.height()) {
        out.y = work.top;
    } else {
        out.y = std::clamp(y, work.top, work.bottom - height);
    }
    return out;
}

}  // namespace ui_layout
