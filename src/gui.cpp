// 叠加层界面实现（t7）：Win32 逐像素 Alpha 分层窗口 + D3D11 离屏渲染 + ImGui compact 四分页。
//
// 透明/呈现方案：WS_EX_LAYERED + D3D11 离屏 RTV（BGRA8）→ staging 回读 → UpdateLayeredWindow(ULW_ALPHA)。
//           以 (0,0,0,0) 清屏，ImGui 输出预乘 Alpha，直接作为 ULW 的 32bpp top-down DIB 源；
//           命中测试由系统按分层窗口的 Alpha 决定（不透明像素可点击、全透明像素穿透），不再使用 LWA_COLORKEY。
// 拖动：标题栏空白处按住左键拖动（手动 SetWindowPos，避免系统模态拖动卡住渲染循环）。
// 热键：INSERT（config.overlay_hotkey_vk）显隐由引擎钩子线程切换；
//       GUI 每帧把 engine 的 overlay_visible 同步到窗口样式；钩子不可用时 GUI 回退轮询热键。
#include "gui.hpp"

#include "dpi.hpp"
#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"
#include "strafe.hpp"
#include "ui_layout.hpp"

#include <d3d11.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>

// imgui_impl_win32.h 已声明（IMGUI_IMPL_API）。这里再显式声明一次，保证与后端链接一致。
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace gui {
namespace {

constexpr wchar_t kWindowClass[] = L"ApexHelperOverlayWindow";
constexpr wchar_t kWindowTitle[] = L"Apex Helper";
constexpr int kBaseWidth = 500;       // 100% 缩放、96 DPI 下的客户区尺寸（逻辑像素）
constexpr int kBaseHeight = 600;
constexpr float kBaseFontSize = 17.0f;

const ImVec4 kTextGood(0.50f, 0.85f, 0.60f, 1.0f);
const ImVec4 kTextWarn(0.96f, 0.74f, 0.36f, 1.0f);
const ImVec4 kTextBad(0.96f, 0.45f, 0.45f, 1.0f);
const ImVec4 kTextAccent(0.55f, 0.80f, 1.0f, 1.0f);

template <typename T>
void safe_release(T*& p) {
    if (p != nullptr) {
        p->Release();
        p = nullptr;
    }
}

std::string format(const char* fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return std::string(buf);
}

// ------------------------------------------------------------------ 帧耗时统计
// 分段计时（steady_clock）：帧内只累加局部 FrameTimes（无分配、无 I/O），帧末把"上一帧"快照发布到
// 原子量供状态页读取；日志由常驻 FILE* 每秒写一行聚合（各阶段 avg/max、帧数、FPS），不在每帧打开文件。
enum Stage : int {
    kStageLoop = 0,     // 主循环框架：消息泵 + sync_runtime_state + 界面缩放应用
    kStageNewFrame,     // ImGui_ImplWin32_NewFrame + ImGui_ImplDX11_NewFrame + ImGui::NewFrame
    kStageUiBuild,      // draw_overlay：构建界面
    kStageImGuiRender,  // ImGui::Render：生成 draw data
    kStageD3dDraw,      // OMSetRenderTargets + ClearRenderTargetView + RenderDrawData
    kStageCopy,         // CopyResource(target -> staging)
    kStageMap,          // Map(staging, READ)：包含等待 GPU 拷贝完成
    kStageDibCopy,      // staging -> DIB 的 memcpy（行跨度不同则逐行）
    kStageUnmap,        // Unmap(staging)
    kStageUlw,          // GetWindowRect + UpdateLayeredWindow
    kStageSleep,        // 可见路径帧率上限的等待（补齐到 1/60s）；隐藏时的 Sleep(10) 记在 idle_*
    kStageTotal,        // 主动耗时：循环迭代起点 -> 渲染完成（不含限流等待）
    kStageInterval,     // 帧间隔：循环迭代起点 -> 限流等待结束（≈ total + sleep；目标 16.67ms）
    kStageCount
};

struct StageInfo {
    const char* key;    // 日志字段前缀
    const char* label;  // 状态页标签
};

constexpr StageInfo kStageInfo[kStageCount] = {
    {"loop", "主循环框架"},
    {"newframe", "ImGui NewFrame"},
    {"uibuild", "UI 构建"},
    {"imgui_render", "ImGui::Render"},
    {"d3d_draw", "D3D 清屏+绘制"},
    {"copy", "CopyResource"},
    {"map", "Map 回读"},
    {"dib_copy", "DIB 逐行拷贝"},
    {"unmap", "Unmap"},
    {"ulw", "ULW 呈现"},
    {"sleep", "Sleep/限流"},
    {"total", "主动耗时合计"},
    {"interval", "帧间隔(含限流)"},
};

using Clock = std::chrono::steady_clock;

inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr double kTargetFps = 60.0;  // 可见渲染路径的帧率上限
constexpr double kFrameBudgetMs = 1000.0 / kTargetFps;

struct FrameTimes {
    double ms[kStageCount] = {};
};

// 可见路径帧率上限的等待器：截止点 = 帧开始时刻 + kFrameBudgetMs（以帧起点为基准，不追帧）。
// 普通 Sleep 受系统计时器粒度（可粗到 15.6ms）影响，直接睡 14ms 可能睡过头、打破 16.67ms 预算；
// 这里优先用高分辨率可等待定时器睡掉大部分剩余时间（提前约 0.4ms 唤醒），最后 <1ms 自旋对齐；
// 系统不支持高分辨率定时器时退回 Sleep。等待本身计入 kStageSleep，主动耗时（kStageTotal）不含等待。
class FramePacer {
public:
    FramePacer() {
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (timer_ == nullptr) timer_ = CreateWaitableTimerW(nullptr, FALSE, nullptr);
    }
    ~FramePacer() {
        if (timer_ != nullptr) CloseHandle(timer_);
    }
    FramePacer(const FramePacer&) = delete;
    FramePacer& operator=(const FramePacer&) = delete;

    // 等到 deadline 后返回；已过截止点则立即返回（超预算的帧不补睡、不追帧）。
    void wait_until(Clock::time_point deadline) {
        for (;;) {
            const Clock::time_point now = Clock::now();
            if (now >= deadline) return;
            const double remain_ms = std::chrono::duration<double, std::milli>(deadline - now).count();
            if (remain_ms > 1.0) {
                if (timer_ != nullptr) {
                    // 负值 = 相对到期时间（100ns 单位）；提前约 0.4ms 唤醒，余量由下方自旋补齐。
                    LONGLONG due_100ns = static_cast<LONGLONG>((remain_ms - 0.4) * 10000.0);
                    if (due_100ns < 1) due_100ns = 1;
                    LARGE_INTEGER due{};
                    due.QuadPart = -due_100ns;
                    if (SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) {
                        WaitForSingleObject(timer_, INFINITE);
                        continue;
                    }
                }
                Sleep(static_cast<DWORD>(remain_ms - 1.0));  // 兜底：无高分辨率定时器时精度受系统粒度限制
            } else {
                YieldProcessor();  // 最后 1ms 自旋对齐
            }
        }
    }

private:
    HANDLE timer_ = nullptr;
};

// 状态页读取的快照：上一帧各阶段耗时 + 最近一个完整统计秒的 avg/max/FPS。
struct FrameTimingShared {
    std::atomic<double> last_ms[kStageCount];
    std::atomic<double> window_avg_ms[kStageCount];
    std::atomic<double> window_max_ms[kStageCount];
    std::atomic<double> window_fps{0.0};
    std::atomic<unsigned long long> window_frames{0};

    FrameTimingShared() {
        for (int i = 0; i < kStageCount; ++i) {
            last_ms[i].store(0.0, std::memory_order_relaxed);
            window_avg_ms[i].store(0.0, std::memory_order_relaxed);
            window_max_ms[i].store(0.0, std::memory_order_relaxed);
        }
    }
};

// 一个统计秒内的累加器，仅渲染线程访问，无锁。
struct TimingWindow {
    Clock::time_point start{};
    unsigned long long frames = 0;
    double sum[kStageCount] = {};
    double max[kStageCount] = {};

    // 窗口隐藏时的空转循环（不渲染帧）：Sleep(10) 与整次迭代耗时。
    unsigned long long idle_loops = 0;
    double idle_sleep_sum = 0.0;
    double idle_sleep_max = 0.0;
    double idle_total_sum = 0.0;
    double idle_total_max = 0.0;
};

void publish_last_frame(FrameTimingShared& sh, const FrameTimes& times) {
    for (int i = 0; i < kStageCount; ++i) {
        sh.last_ms[i].store(times.ms[i], std::memory_order_relaxed);
    }
}

void accumulate_frame(TimingWindow& w, const FrameTimes& times) {
    ++w.frames;
    for (int i = 0; i < kStageCount; ++i) {
        w.sum[i] += times.ms[i];
        w.max[i] = std::max(w.max[i], times.ms[i]);
    }
}

void accumulate_idle(TimingWindow& w, double sleep_ms, double total_ms) {
    ++w.idle_loops;
    w.idle_sleep_sum += sleep_ms;
    w.idle_sleep_max = std::max(w.idle_sleep_max, sleep_ms);
    w.idle_total_sum += total_ms;
    w.idle_total_max = std::max(w.idle_total_max, total_ms);
}

// 日志固定写到仓库根 _scratch/frame_timing.log：由源文件路径 <root>/src/gui.cpp 推导仓库根，
// 不依赖进程工作目录或 exe 位置；目录不存在则创建。进程存活期间句柄常驻，每秒追加并 flush 一行。
// startup_line 写在首行（DPI awareness、dpi_scale、窗口/客户区尺寸等启动诊断），随后是格式说明。
FILE* open_frame_timing_log(const std::string& startup_line) {
    std::error_code ec;
    const std::filesystem::path source = std::filesystem::absolute(std::filesystem::path(__FILE__), ec);
    const std::filesystem::path root = source.parent_path().parent_path();
    const std::filesystem::path dir = root / "_scratch";
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path path = dir / "frame_timing.log";
    FILE* file = _wfopen(path.c_str(), L"wb");
    if (file == nullptr) return nullptr;
    if (!startup_line.empty()) {
        std::fputs(startup_line.c_str(), file);
        std::fputc('\n', file);
    }
    std::fputs("# apex_helper frame timing log v2 | steady_clock | milliseconds | one aggregated line per ~1s window\n", file);
    std::fputs("# rendered stages: loop = message pump + sync_runtime_state + UI-scale apply | newframe = ImGui Win32/DX11 NewFrame + ImGui::NewFrame | uibuild = draw_overlay | imgui_render = ImGui::Render | d3d_draw = OMSetRenderTargets + ClearRenderTargetView + RenderDrawData | copy = CopyResource(target->staging) | map = Map(READ), blocks until the GPU copy completes | dib_copy = staging->DIB memcpy (row loop when pitches differ) | unmap = Unmap(staging) | ulw = GetWindowRect + UpdateLayeredWindow | sleep = visible-path frame-limiter wait (fills the 1/60 s budget; hidden-loop Sleep(10) is in idle_*) | total = active loop work (message pump..ULW, before the limiter) | interval = whole frame interval including the limiter wait (target 16.667 ms at 60 FPS)\n", file);
    std::fputs("# visible-path frame cap: 60 FPS (16.667 ms budget measured from frame start; frames over budget are neither padded nor caught up)\n", file);
    std::fputs("# idle_* = hidden-loop iterations (no frame rendered; Sleep(10) in the hide branch): count, sleep avg/max, iteration total avg/max\n", file);
    std::fputs("# fields: time frames elapsed_seconds fps | <stage>_avg <stage>_max ... | idle_loops idle_sleep_avg idle_sleep_max idle_total_avg idle_total_max\n", file);
    std::fflush(file);
    return file;
}

std::string local_timestamp() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    localtime_s(&tm, &now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return std::string(buf);
}

// 距窗口起点 >= 1s 时结算：发布状态页快照，并向日志追加一行；返回是否已结算。
bool flush_timing_window_if_due(FILE* log, TimingWindow& w, FrameTimingShared& sh, Clock::time_point now) {
    const double elapsed = std::chrono::duration<double>(now - w.start).count();
    if (elapsed < 1.0) return false;
    const unsigned long long frames = w.frames;
    const double fps = frames > 0 ? static_cast<double>(frames) / elapsed : 0.0;
    for (int i = 0; i < kStageCount; ++i) {
        const double avg = frames > 0 ? w.sum[i] / static_cast<double>(frames) : 0.0;
        sh.window_avg_ms[i].store(avg, std::memory_order_relaxed);
        sh.window_max_ms[i].store(frames > 0 ? w.max[i] : 0.0, std::memory_order_relaxed);
    }
    sh.window_fps.store(fps, std::memory_order_relaxed);
    sh.window_frames.store(frames, std::memory_order_relaxed);

    if (log != nullptr) {
        std::string line = format("%s frames=%llu elapsed=%.3f fps=%.2f", local_timestamp().c_str(), frames, elapsed, fps);
        for (int i = 0; i < kStageCount; ++i) {
            const double avg = frames > 0 ? w.sum[i] / static_cast<double>(frames) : 0.0;
            const double mx = frames > 0 ? w.max[i] : 0.0;
            line += format(" | %s_avg=%.3f %s_max=%.3f", kStageInfo[i].key, avg, kStageInfo[i].key, mx);
        }
        const double idle_sleep_avg = w.idle_loops > 0 ? w.idle_sleep_sum / static_cast<double>(w.idle_loops) : 0.0;
        const double idle_total_avg = w.idle_loops > 0 ? w.idle_total_sum / static_cast<double>(w.idle_loops) : 0.0;
        line += format(" | idle_loops=%llu idle_sleep_avg=%.3f idle_sleep_max=%.3f idle_total_avg=%.3f idle_total_max=%.3f", w.idle_loops, idle_sleep_avg, w.idle_sleep_max, idle_total_avg, w.idle_total_max);
        std::fputs(line.c_str(), log);
        std::fputc('\n', log);
        std::fflush(log);
    }
    w = TimingWindow{};
    w.start = now;
    return true;
}

// ------------------------------------------------------------------ 小控件
bool input_text(const char* label, std::string& value, size_t max_len = 400) {
    char buf[1024];
    const size_t cap = std::min(max_len, sizeof(buf) - 1);
    const size_t n = std::min(value.size(), cap);
    std::memcpy(buf, value.data(), n);
    buf[n] = '\0';
    if (ImGui::InputText(label, buf, cap + 1)) {
        value.assign(buf);
        return true;
    }
    return false;
}

bool slider_float(const char* label, double& value, float lo, float hi, const char* fmt = "%.2f") {
    float v = static_cast<float>(value);
    if (ImGui::SliderFloat(label, &v, lo, hi, fmt)) {
        value = static_cast<double>(v);
        return true;
    }
    return false;
}

// 百分比滑块：内部值 0..1 或 0.05..1.0，界面按 0..100 显示（整数百分比，无小数，范围先收窄）。
bool slider_percent(const char* label, double& value, float lo_pct, float hi_pct,
                    const char* fmt = "%.0f%%") {
    float pct = static_cast<float>(value * 100.0);
    if (ImGui::SliderFloat(label, &pct, lo_pct, hi_pct, fmt)) {
        value = static_cast<double>(pct) / 100.0;
        return true;
    }
    return false;
}

bool input_int_clamped(const char* label, int& value, int lo, int hi) {
    int v = value;
    if (ImGui::InputInt(label, &v, 0, 0)) {
        value = std::clamp(v, lo, hi);
        return true;
    }
    return false;
}

// ------------------------------------------------------------------ 应用状态
enum class CaptureTarget { None, Trigger, Hotkey };

struct OverlayApp {
    HINSTANCE instance = nullptr;
    HWND hwnd = nullptr;
    engine::Engine* engine = nullptr;
    config::AppConfig cfg;          // 界面工作副本（可暂时不合法，引擎侧 set_config 会 clamp）
    std::string config_path;

    bool done = false;
    bool dirty = false;
    std::string message;
    bool message_error = false;

    // D3D11：离屏渲染到 BGRA8 纹理，回读 staging 后经 UpdateLayeredWindow 呈现（逐像素 Alpha）。
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    ID3D11Texture2D* target = nullptr;      // 离屏颜色目标（D3D11_BIND_RENDER_TARGET）
    ID3D11Texture2D* staging = nullptr;     // CPU 可读回读纹理
    ID3D11RenderTargetView* rtv = nullptr;
    UINT width = 0;
    UINT height = 0;

    // UpdateLayeredWindow(ULW_ALPHA) 的 32bpp top-down DIB 源
    HDC dib_dc = nullptr;
    HBITMAP dib_bitmap = nullptr;
    HGDIOBJ dib_old_bitmap = nullptr;
    void* dib_bits = nullptr;

    std::string present_mode;
    std::string d3d_error;

    // ImGui
    ImGuiStyle base_style;
    float dpi_scale = 1.0f;
    float applied_ui_scale = 1.0f;  // 实际生效的界面缩放（工作区不足时可能小于 cfg.ui_scale）
    float pending_ui_scale = 0.0f;  // >0：下一帧应用
    bool layout_shrunk = false;     // 最近一次布局因工作区不足按比例收缩
    bool ui_ready = false;          // ImGui 上下文/样式已初始化，可在 WM_DPICHANGED 中即时重排
    bool pending_dpi_anchor = false;  // WM_DPICHANGED 早于 ui_ready 时暂存的建议位置
    int pending_dpi_x = 0;
    int pending_dpi_y = 0;
    std::string dpi_awareness;      // 启动时进程/窗口 DPI awareness 名称（状态页/日志用）
    bool chinese_font = false;
    std::string font_name;

    // 按键捕获
    CaptureTarget capture = CaptureTarget::None;
    bool prev_down[256] = {};
    int capture_warmup = 0;

    // 钩子不可用时的热键轮询回退
    bool prev_overlay_key = false;

    // 已应用到窗口的运行状态
    bool applied_visible = true;

    // 帧耗时：上一帧各阶段与最近 1 秒聚合（状态页读取；渲染线程写入）。
    FrameTimingShared timing;
};

OverlayApp* g_app = nullptr;  // 仅 WndProc 需要在无用户数据指针时访问（极少用到）

// 定义见下方「样式 / 字体 / 缩放」段；WndProc 的 WM_DPICHANGED 需要即时重排。
void apply_ui_scale(OverlayApp& app, float ui_scale, bool has_anchor, int anchor_x, int anchor_y);

LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (ImGui::GetCurrentContext() != nullptr &&
        ImGui_ImplWin32_WndProcHandler(hwnd, msg, wparam, lparam)) {
        return 1;
    }
    switch (msg) {
        case WM_DPICHANGED:
            if (g_app != nullptr) {
                OverlayApp& app = *g_app;
                // wParam：LOWORD = X DPI，HIWORD = Y DPI（两者相等）；lParam = 系统建议的新窗口矩形
                // （已按新 DPI 缩放并定位到目标显示器）。重读 dpi_scale 后立即按建议位置 + 工作区适配
                // 重新计算样式/字体/窗口/离屏目标；工作区不足时仍按比例收缩，不采用超出工作区的尺寸。
                const UINT new_dpi = HIWORD(wparam);
                app.dpi_scale = new_dpi >= 48 ? static_cast<float>(new_dpi) / 96.0f
                                              : dpi::scale_for_window(hwnd);
                if (!(app.dpi_scale > 0.0f)) app.dpi_scale = 1.0f;
                const RECT* suggested = reinterpret_cast<const RECT*>(lparam);
                const int ax = suggested != nullptr ? suggested->left : 0;
                const int ay = suggested != nullptr ? suggested->top : 0;
                if (app.ui_ready && app.hwnd != nullptr) {
                    const float ui_scale = static_cast<float>(std::clamp(app.cfg.ui_scale, 0.5, 3.0));
                    apply_ui_scale(app, ui_scale, suggested != nullptr, ax, ay);
                } else {
                    app.pending_dpi_anchor = suggested != nullptr;
                    app.pending_dpi_x = ax;
                    app.pending_dpi_y = ay;
                }
                return 0;
            }
            break;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            if (g_app != nullptr) g_app->done = true;
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

// ------------------------------------------------------------------ D3D11（离屏渲染 + 逐像素 Alpha 分层呈现）
void release_dib(OverlayApp& app) {
    if (app.dib_dc != nullptr) {
        if (app.dib_old_bitmap != nullptr) SelectObject(app.dib_dc, app.dib_old_bitmap);
        if (app.dib_bitmap != nullptr) DeleteObject(app.dib_bitmap);
        DeleteDC(app.dib_dc);
    }
    app.dib_dc = nullptr;
    app.dib_bitmap = nullptr;
    app.dib_old_bitmap = nullptr;
    app.dib_bits = nullptr;
}

void release_render_target(OverlayApp& app) {
    if (app.context != nullptr) app.context->OMSetRenderTargets(0, nullptr, nullptr);
    safe_release(app.rtv);
    safe_release(app.staging);
    safe_release(app.target);
    release_dib(app);
}

// 创建离屏颜色目标、回读 staging 与 UpdateLayeredWindow 用的 top-down DIB 源。
// 所有资源尺寸 = 客户区像素尺寸；窗口尺寸变化时整体重建。
bool create_render_target(OverlayApp& app) {
    release_render_target(app);
    if (app.device == nullptr || app.width == 0 || app.height == 0) {
        app.d3d_error = "离屏渲染目标尺寸无效";
        return false;
    }

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = app.width;
    desc.Height = app.height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_RENDER_TARGET;
    desc.CPUAccessFlags = 0;
    desc.MiscFlags = 0;
    HRESULT hr = app.device->CreateTexture2D(&desc, nullptr, &app.target);
    if (FAILED(hr)) {
        app.d3d_error = "CreateTexture2D(离屏颜色目标) 失败";
        return false;
    }
    hr = app.device->CreateRenderTargetView(app.target, nullptr, &app.rtv);
    if (FAILED(hr)) {
        app.d3d_error = "CreateRenderTargetView(离屏) 失败";
        release_render_target(app);
        return false;
    }

    D3D11_TEXTURE2D_DESC staging_desc = desc;
    staging_desc.Usage = D3D11_USAGE_STAGING;
    staging_desc.BindFlags = 0;
    staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    hr = app.device->CreateTexture2D(&staging_desc, nullptr, &app.staging);
    if (FAILED(hr)) {
        app.d3d_error = "CreateTexture2D(回读 staging) 失败";
        release_render_target(app);
        return false;
    }

    // ULW 的源位图：32bpp BI_RGB、负高度 = top-down，字节序 BGRA，与 D3D 纹理逐字节一致。
    HDC screen_dc = GetDC(nullptr);
    if (screen_dc == nullptr) {
        app.d3d_error = "GetDC(nullptr) 失败";
        release_render_target(app);
        return false;
    }
    app.dib_dc = CreateCompatibleDC(screen_dc);
    ReleaseDC(nullptr, screen_dc);
    if (app.dib_dc == nullptr) {
        app.d3d_error = "CreateCompatibleDC 失败";
        release_render_target(app);
        return false;
    }
    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = static_cast<LONG>(app.width);
    bmi.bmiHeader.biHeight = -static_cast<LONG>(app.height);
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    app.dib_bitmap = CreateDIBSection(app.dib_dc, &bmi, DIB_RGB_COLORS, &app.dib_bits, nullptr, 0);
    if (app.dib_bitmap == nullptr || app.dib_bits == nullptr) {
        app.d3d_error = "CreateDIBSection 失败";
        release_render_target(app);
        return false;
    }
    app.dib_old_bitmap = SelectObject(app.dib_dc, app.dib_bitmap);
    if (app.dib_old_bitmap == nullptr || app.dib_old_bitmap == HGDI_ERROR) {
        app.dib_old_bitmap = nullptr;
        app.d3d_error = "SelectObject(DIB) 失败";
        release_render_target(app);
        return false;
    }
    return true;
}

// 创建 D3D11 设备（硬件优先，失败回退 WARP）并建立离屏渲染目标。
// 不再创建 DXGI swapchain：画面经 staging 回读后交给 UpdateLayeredWindow(ULW_ALPHA) 呈现。
bool create_d3d(OverlayApp& app) {
    D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    const UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags, levels,
                                   static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION, &app.device,
                                   nullptr, &app.context);
    if (FAILED(hr)) {
        // 没有硬件 D3D11 时退回 WARP 软件设备。
        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, levels,
                               static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION, &app.device, nullptr,
                               &app.context);
    }
    if (FAILED(hr) || app.device == nullptr || app.context == nullptr) {
        app.d3d_error = "D3D11CreateDevice 失败";
        safe_release(app.context);
        safe_release(app.device);
        return false;
    }
    if (!create_render_target(app)) {
        safe_release(app.context);
        safe_release(app.device);
        return false;
    }
    app.present_mode = "UpdateLayeredWindow（预乘 Alpha，ULW_ALPHA）";
    app.d3d_error.clear();
    return true;
}

void resize_render_target(OverlayApp& app, UINT w, UINT h) {
    if (app.device == nullptr || w == 0 || h == 0) return;
    if (w == app.width && h == app.height && app.rtv != nullptr && app.staging != nullptr &&
        app.dib_bits != nullptr) {
        return;
    }
    app.width = w;
    app.height = h;
    if (!create_render_target(app)) {
        // d3d_error 已记录；render_frame 在资源缺失时跳过呈现。
    }
}

// 设备丢失（驱动更新/GPU 复位）后重建 D3D 设备与离屏渲染目标，并重新初始化 ImGui DX11 后端。
void rebuild_device(OverlayApp& app) {
    ImGui_ImplDX11_Shutdown();
    release_render_target(app);
    safe_release(app.context);
    safe_release(app.device);
    app.present_mode.clear();
    if (create_d3d(app)) {
        ImGui_ImplDX11_Init(app.device, app.context);
        app.d3d_error.clear();
    }
}

// ------------------------------------------------------------------ 样式 / 字体 / 缩放
void setup_style(ImGuiStyle& style) {
    style.WindowPadding = ImVec2(12.0f, 10.0f);
    style.FramePadding = ImVec2(7.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 7.0f);
    style.ItemInnerSpacing = ImVec2(6.0f, 4.0f);
    style.CellPadding = ImVec2(6.0f, 3.0f);
    style.ScrollbarSize = 12.0f;
    style.GrabMinSize = 11.0f;
    style.WindowRounding = 6.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.PopupRounding = 5.0f;
    style.ScrollbarRounding = 6.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 4.0f;
    style.WindowBorderSize = 1.0f;
    style.ChildBorderSize = 1.0f;
    style.FrameBorderSize = 0.0f;
    style.TabBarBorderSize = 1.0f;
    style.SeparatorTextBorderSize = 1.0f;
    style.SeparatorTextPadding = ImVec2(10.0f, 5.0f);
    style.WindowTitleAlign = ImVec2(0.0f, 0.5f);

    ImVec4* c = style.Colors;
    c[ImGuiCol_Text] = ImVec4(0.90f, 0.93f, 0.98f, 1.00f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.52f, 0.57f, 0.66f, 1.00f);
    c[ImGuiCol_WindowBg] = ImVec4(0.070f, 0.080f, 0.105f, 1.00f);
    c[ImGuiCol_ChildBg] = ImVec4(0.095f, 0.108f, 0.140f, 1.00f);
    c[ImGuiCol_PopupBg] = ImVec4(0.085f, 0.098f, 0.130f, 1.00f);
    c[ImGuiCol_Border] = ImVec4(0.26f, 0.34f, 0.50f, 0.75f);
    c[ImGuiCol_BorderShadow] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    c[ImGuiCol_FrameBg] = ImVec4(0.135f, 0.155f, 0.205f, 1.00f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.19f, 0.23f, 0.31f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.23f, 0.29f, 0.41f, 1.00f);
    c[ImGuiCol_TitleBg] = ImVec4(0.070f, 0.080f, 0.105f, 1.00f);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.10f, 0.12f, 0.16f, 1.00f);
    c[ImGuiCol_TitleBgCollapsed] = ImVec4(0.070f, 0.080f, 0.105f, 1.00f);
    c[ImGuiCol_MenuBarBg] = ImVec4(0.10f, 0.12f, 0.16f, 1.00f);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0.070f, 0.080f, 0.105f, 1.00f);
    c[ImGuiCol_ScrollbarGrab] = ImVec4(0.26f, 0.34f, 0.50f, 1.00f);
    c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.33f, 0.44f, 0.64f, 1.00f);
    c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.40f, 0.54f, 0.78f, 1.00f);
    c[ImGuiCol_CheckMark] = ImVec4(0.45f, 0.75f, 1.00f, 1.00f);
    c[ImGuiCol_SliderGrab] = ImVec4(0.36f, 0.56f, 0.88f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.50f, 0.72f, 1.00f, 1.00f);
    c[ImGuiCol_Button] = ImVec4(0.16f, 0.24f, 0.38f, 1.00f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.24f, 0.36f, 0.56f, 1.00f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.30f, 0.46f, 0.70f, 1.00f);
    c[ImGuiCol_Header] = ImVec4(0.20f, 0.30f, 0.48f, 1.00f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.26f, 0.39f, 0.60f, 1.00f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.32f, 0.48f, 0.74f, 1.00f);
    c[ImGuiCol_Separator] = ImVec4(0.26f, 0.34f, 0.50f, 0.60f);
    c[ImGuiCol_SeparatorHovered] = ImVec4(0.40f, 0.54f, 0.78f, 0.90f);
    c[ImGuiCol_SeparatorActive] = ImVec4(0.50f, 0.66f, 0.94f, 1.00f);
    c[ImGuiCol_ResizeGrip] = ImVec4(0.26f, 0.34f, 0.50f, 0.50f);
    c[ImGuiCol_ResizeGripHovered] = ImVec4(0.36f, 0.56f, 0.88f, 0.80f);
    c[ImGuiCol_ResizeGripActive] = ImVec4(0.50f, 0.72f, 1.00f, 1.00f);
    c[ImGuiCol_Tab] = ImVec4(0.105f, 0.125f, 0.165f, 1.00f);
    c[ImGuiCol_TabHovered] = ImVec4(0.24f, 0.36f, 0.56f, 1.00f);
    c[ImGuiCol_TabSelected] = ImVec4(0.20f, 0.32f, 0.52f, 1.00f);
    c[ImGuiCol_TabSelectedOverline] = ImVec4(0.50f, 0.72f, 1.00f, 1.00f);
    c[ImGuiCol_TabDimmed] = ImVec4(0.085f, 0.098f, 0.130f, 1.00f);
    c[ImGuiCol_TabDimmedSelected] = ImVec4(0.17f, 0.27f, 0.44f, 1.00f);
    c[ImGuiCol_TabDimmedSelectedOverline] = ImVec4(0.40f, 0.58f, 0.84f, 1.00f);
    c[ImGuiCol_TableHeaderBg] = ImVec4(0.13f, 0.16f, 0.22f, 1.00f);
    c[ImGuiCol_TableBorderStrong] = ImVec4(0.26f, 0.34f, 0.50f, 0.75f);
    c[ImGuiCol_TableBorderLight] = ImVec4(0.20f, 0.26f, 0.38f, 0.60f);
    c[ImGuiCol_TableRowBg] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    c[ImGuiCol_TableRowBgAlt] = ImVec4(1.00f, 1.00f, 1.00f, 0.03f);
    c[ImGuiCol_TextSelectedBg] = ImVec4(0.30f, 0.46f, 0.70f, 0.80f);
    c[ImGuiCol_PlotLines] = ImVec4(0.50f, 0.72f, 1.00f, 1.00f);
    c[ImGuiCol_PlotLinesHovered] = ImVec4(0.96f, 0.74f, 0.36f, 1.00f);
    c[ImGuiCol_PlotHistogram] = ImVec4(0.50f, 0.72f, 1.00f, 1.00f);
    c[ImGuiCol_PlotHistogramHovered] = ImVec4(0.96f, 0.74f, 0.36f, 1.00f);
    c[ImGuiCol_NavCursor] = ImVec4(0.50f, 0.72f, 1.00f, 1.00f);
}

// 中文字体：C:/Windows/Fonts/msyh.ttc（微软雅黑）优先，缺失时尝试其他中文字体，最后回退 ImGui 默认字体。
void load_fonts(OverlayApp& app) {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();
    app.chinese_font = false;
    app.font_name.clear();

    struct FontCandidate {
        const wchar_t* path;
        const char* name;
    };
    const FontCandidate candidates[] = {
        {L"C:/Windows/Fonts/msyh.ttc", "Microsoft YaHei (msyh.ttc)"},
        {L"C:/Windows/Fonts/msyh.ttf", "Microsoft YaHei (msyh.ttf)"},
        {L"C:/Windows/Fonts/simhei.ttf", "SimHei (simhei.ttf)"},
        {L"C:/Windows/Fonts/simsun.ttc", "SimSun (simsun.ttc)"},
    };
    for (const FontCandidate& cand : candidates) {
        if (GetFileAttributesW(cand.path) == INVALID_FILE_ATTRIBUTES) continue;
        // 字体路径仅含 ASCII，宽字符直接转窄字符即可。
        std::string path;
        for (const wchar_t* p = cand.path; *p != L'\0'; ++p) path.push_back(static_cast<char>(*p));
        if (io.Fonts->AddFontFromFileTTF(path.c_str(), kBaseFontSize) != nullptr) {
            app.chinese_font = true;
            app.font_name = cand.name;
            return;
        }
    }
    io.Fonts->AddFontDefault();
    app.font_name = "ImGui 默认字体";
}

// 当前窗口所在显示器的工作区（物理像素）；查询失败时回退主显示器工作区。
RECT work_area_for_window(HWND hwnd) {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    HMONITOR mon = nullptr;
    if (hwnd != nullptr && IsWindow(hwnd)) mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    if (mon == nullptr) mon = MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    if (mon != nullptr && GetMonitorInfoW(mon, &mi)) return mi.rcWork;
    RECT work{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    return work;
}

RECT work_area_for_point(int x, int y) {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    const HMONITOR mon = MonitorFromPoint(POINT{x, y}, MONITOR_DEFAULTTONEAREST);
    if (mon != nullptr && GetMonitorInfoW(mon, &mi)) return mi.rcWork;
    RECT work{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    return work;
}

ui_layout::Rect to_layout_rect(const RECT& r) noexcept {
    return ui_layout::Rect{r.left, r.top, r.right, r.bottom};
}

struct LayoutPlan {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    float scale = 1.0f;
    bool shrunk = false;
};

// 计算窗口尺寸/位置：期望物理倍率 = dpi_scale × ui_scale，超出当前显示器工作区则等比收缩；
// 位置以 anchor（如 WM_DPICHANGED 的建议位置）或当前窗口位置为基准，再 clamp 回工作区。
LayoutPlan plan_layout(OverlayApp& app, float ui_scale, bool has_anchor, int anchor_x,
                       int anchor_y) {
    // WM_DPICHANGED 的建议位置位于目标显示器：按锚点所在显示器取工作区，避免仍用旧显示器工作区。
    const RECT work = has_anchor ? work_area_for_point(anchor_x + 1, anchor_y + 1)
                                 : work_area_for_window(app.hwnd);
    const ui_layout::FitResult fit = ui_layout::fit_to_work_area(
        app.dpi_scale * ui_scale, kBaseWidth, kBaseHeight, work.right - work.left,
        work.bottom - work.top);
    int x = anchor_x;
    int y = anchor_y;
    if (!has_anchor) {
        RECT rc{};
        GetWindowRect(app.hwnd, &rc);
        x = rc.left;
        y = rc.top;
    }
    const ui_layout::Placement p =
        ui_layout::place_in_work_area(x, y, fit.width, fit.height, to_layout_rect(work));
    LayoutPlan plan;
    plan.x = p.x;
    plan.y = p.y;
    plan.width = p.width;
    plan.height = p.height;
    plan.scale = fit.scale;
    plan.shrunk = fit.shrunk;
    return plan;
}

// 应用 DPI × 界面缩放：重建样式（从 base_style 复制后整体缩放）、字号与窗口/离屏渲染尺寸。
// 工作区不足时按比例收缩：字体/样式/窗口/离屏目标全部使用同一个收缩后的倍率，
// applied_ui_scale 记录实际生效的界面缩放（可能小于 ui_scale），ui_scale 本身（配置值）不变。
// has_anchor/anchor_x/anchor_y：WM_DPICHANGED 传入系统建议矩形的位置作为锚点。
void apply_ui_scale(OverlayApp& app, float ui_scale, bool has_anchor, int anchor_x, int anchor_y) {
    ui_scale = std::clamp(ui_scale, 0.5f, 3.0f);
    const LayoutPlan plan = plan_layout(app, ui_scale, has_anchor, anchor_x, anchor_y);
    const float s = plan.scale;
    ImGuiStyle& style = ImGui::GetStyle();
    style = app.base_style;
    style.FontSizeBase = kBaseFontSize * s;
    style.ScaleAllSizes(s);
    app.applied_ui_scale = (app.dpi_scale > 0.0f) ? (s / app.dpi_scale) : ui_scale;
    app.layout_shrunk = plan.shrunk;
    app.width = static_cast<UINT>(plan.width);
    app.height = static_cast<UINT>(plan.height);
    SetWindowPos(app.hwnd, nullptr, plan.x, plan.y, plan.width, plan.height,
                 SWP_NOZORDER | SWP_NOACTIVATE);
    if (app.device != nullptr) resize_render_target(app, app.width, app.height);
}

// 拖动结束后把窗口整体 clamp 回其所在显示器工作区（防止快速拖拽/分辨率变化后出屏）。
void clamp_window_to_work_area(OverlayApp& app) {
    if (app.hwnd == nullptr) return;
    RECT rc{};
    if (!GetWindowRect(app.hwnd, &rc)) return;
    const RECT work = work_area_for_window(app.hwnd);
    const ui_layout::Placement p =
        ui_layout::place_in_work_area(rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top,
                                      to_layout_rect(work));
    if (p.x != rc.left || p.y != rc.top) {
        SetWindowPos(app.hwnd, nullptr, p.x, p.y, 0, 0,
                     SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
    }
}

// ------------------------------------------------------------------ 按键捕获 / 热键回退
void begin_capture(OverlayApp& app, CaptureTarget target) {
    app.capture = target;
    app.capture_warmup = 2;
    for (int vk = 0; vk < 256; ++vk) {
        app.prev_down[vk] = (GetAsyncKeyState(vk) & 0x8000) != 0;
    }
    app.engine->set_hotkey_capture(true);
}

void finish_capture(OverlayApp& app) {
    app.capture = CaptureTarget::None;
    app.engine->set_hotkey_capture(false);
}

// 轮询按键边沿；捕获期间由调用方保证热键已被引擎抑制。ESC 取消。
void poll_capture(OverlayApp& app) {
    if (app.capture == CaptureTarget::None) return;

    bool down_now[256] = {};
    if (app.capture_warmup > 0) {
        --app.capture_warmup;
        for (int vk = 1; vk <= 254; ++vk) {
            down_now[vk] = (GetAsyncKeyState(vk) & 0x8000) != 0;
        }
        std::memcpy(app.prev_down, down_now, sizeof(down_now));
        return;
    }

    int pressed = 0;
    auto probe = [&](int vk) {
        if (pressed != 0 || vk <= 0 || vk > 254) return;
        const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
        down_now[vk] = down;
        if (down && !app.prev_down[vk]) pressed = vk;
    };

    // 优先级：ESC 取消 > 鼠标键（仅触发键允许）> 键盘键。
    probe(VK_ESCAPE);
    if (app.capture == CaptureTarget::Trigger) {
        probe(VK_XBUTTON2);
        probe(VK_XBUTTON1);
        probe(VK_MBUTTON);
        probe(VK_RBUTTON);
        probe(VK_LBUTTON);
    }
    for (int vk = 0x08; vk <= 0xFE && pressed == 0; ++vk) {
        if (vk == VK_ESCAPE) continue;
        if (vk >= VK_LBUTTON && vk <= VK_XBUTTON2) continue;  // 0x01..0x06 鼠标键上面已处理
        probe(vk);
    }
    std::memcpy(app.prev_down, down_now, sizeof(down_now));
    if (pressed == 0) return;

    if (pressed != VK_ESCAPE) {
        if (app.capture == CaptureTarget::Trigger) {
            app.cfg.trigger_vk = pressed;
        } else {
            app.cfg.overlay_hotkey_vk = pressed;
        }
        app.engine->set_config(app.cfg);
        app.dirty = true;
        app.message.clear();
    }
    finish_capture(app);
}

// 钩子不可用（安装失败）时由 GUI 轮询显隐热键，保证 INSERT 仍可用。
void poll_hotkeys_fallback(OverlayApp& app, bool hook_active) {
    const int overlay_vk = app.cfg.overlay_hotkey_vk;
    auto is_down = [](int vk) { return vk > 0 && (GetAsyncKeyState(vk) & 0x8000) != 0; };
    const bool overlay_down = is_down(overlay_vk);
    if (!hook_active && app.applied_visible) {
        if (overlay_down && !app.prev_overlay_key) app.engine->toggle_overlay();
    }
    app.prev_overlay_key = overlay_down;
}

// ------------------------------------------------------------------ 四个分页
bool draw_tab_aim(OverlayApp& app, const engine::Status& st) {
    bool changed = false;
    config::AppConfig& c = app.cfg;

    // 只保留 4 个瞄准行为参数：检测区域边长 / 吸附强度 / 平滑 / 瞄准位置（吸附半径由 ROI 派生）。
    // 其余（核心区比例、衰减指数、单帧限速、死区、NMS、类别策略）均为内部固定值。
    ImGui::SeparatorText("磁吸瞄准（4 个参数，按住触发键生效）");
    {
        int roi = std::clamp(c.roi_side_px, apex::kRoiSideMinPx, apex::kRoiSideMaxPx);
        // 留出右侧只读派生值的空间（滑块 + 同行的“吸附半径≈… · 边距…”）。
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.52f);
        if (ImGui::SliderInt("检测区域边长 (px)", &roi, apex::kRoiSideMinPx, apex::kRoiSideMaxPx)) {
            c.roi_side_px = roi;
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("100–1152 px：检测区域是客户区中心的正方形，边长 = 本参数（100 就是 100×100，\n"
                              "不强制 32 对齐）。客户区短边更小时实际区域收缩到短边。\n"
                              "吸附半径由边长派生、不再单独设置：\n"
                              "  边距 = min(96, 边长/6)；吸附半径 = clamp(边长/2 − 边距, 40, 边长/2)\n"
                              "  例：100 → 半径 40/边距 16；416 → 139/69；608 → 208/96；1152 → 480/96。\n"
                              "100×100 的代价：320 模型需 3.2× 上采样（416 模型 4.16×），远离训练尺度，\n"
                              "检测分数可能下降，且边缘目标框更易被裁切。");
        }
        const int margin = apex::roi_side_margin_px(roi);
        const int radius = static_cast<int>(apex::roi_derived_aim_radius_px(roi));
        ImGui::SameLine();
        ImGui::TextColored(kTextAccent, "吸附半径≈%dpx · 边距%dpx", radius, margin);
        if (roi < 576) {
            ImGui::TextColored(kTextWarn,
                               "ROI < 576px：边距按 ROI/6 缩小（不足 96px），边缘框更易被裁。");
        }
        if (st.frame_width > 0 && (st.frame_width != roi || st.frame_height != roi)) {
            ImGui::TextColored(kTextWarn,
                               "客户区短边 < ROI：实际检测区域 %dx%d，有效吸附半径≈%dpx。",
                               st.frame_width, st.frame_height, st.aim_radius_px);
        }
    }
    changed |= slider_percent("吸附强度", c.aim_strength, 5.0f, 100.0f);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("5–100%%：核心区内每帧消除剩余误差的比例；越大吸附越强、越跟手。");
    }
    changed |= slider_percent("平滑（越小越稳，越大越跟手）", c.smoothing, 5.0f, 95.0f);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("5–95%%：EMA 系数；越小越平滑稳定，越大响应越快。");
    }
    {
        int target_fps = std::clamp(c.target_fps, config::kTargetFpsMin, config::kTargetFpsMax);
        if (ImGui::SliderInt("推理目标帧率 (FPS)", &target_fps, config::kTargetFpsMin,
                             config::kTargetFpsMax)) {
            c.target_fps = target_fps;
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "30–500 FPS（默认 240；500 近似不设限）。\n"
                "aim 循环每帧预算 = 1000 / 目标帧率 ms：处理完（含等新帧）未用完预算就等待补齐，\n"
                "超预算不追帧。用于按机器能力限制负载、让实际 FPS 可控；\n"
                "抓屏线程不按显示器刷新率节拍设限，始终把最新帧放进邮箱（来不及消费的旧帧被覆盖）。");
        }
        ImGui::TextDisabled("目标帧率只限制推理/瞄准循环；显示器刷新率只是抓屏供给的客观上限。");
    }
    int bone = (c.bone_preference == "chest") ? 1 : 0;
    if (ImGui::Combo("瞄准位置", &bone, "头部（框上 15%）\0胸部（框上 38%）\0")) {
        c.bone_preference = (bone == 1) ? "chest" : "head";
        changed = true;
    }
    ImGui::TextDisabled("检测区域 = 客户区中心正方形（边长=参数值）；吸附半径由 ROI 派生：");
    ImGui::TextDisabled("半径 = clamp(ROI/2 − min(96, ROI/6), 40, ROI/2)，选靶/磁吸共用。");
    if (st.frame_width > 0) {
        ImGui::TextDisabled("当前区域 %dx%d · 客户区 %dx%d · 有效半径 %dpx", st.frame_width,
                            st.frame_height, st.frame_client_width, st.frame_client_height,
                            st.aim_radius_px);
    }
    ImGui::TextDisabled("比例磁吸：核心区 25%% 吸附半径满磁力、边缘弱吸；近中心自动收敛");
    ImGui::TextDisabled("（死区 0.75px、不越过目标、候选滞回），不再绕圈。");
    ImGui::TextDisabled("内部固定：限速 40px、边缘指数 1.5、重复框去重 0.65；选靶敌人→倒地。");

    ImGui::Spacing();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("触发键");
    ImGui::SameLine();
    if (c.trigger_vk == 0) {
        ImGui::TextColored(kTextWarn, "已禁用（不触发）");
    } else {
        ImGui::TextColored(kTextAccent, "%s (VK 0x%02X)", strafe::vk_name(c.trigger_vk).c_str(),
                           static_cast<unsigned>(c.trigger_vk));
    }
    ImGui::SameLine();
    if (app.capture == CaptureTarget::Trigger) {
        ImGui::TextColored(kTextWarn, "请按下新的触发键… (ESC 取消；支持鼠标侧键)");
    } else {
        if (ImGui::SmallButton("设置触发键")) begin_capture(app, CaptureTarget::Trigger);
        ImGui::SameLine();
        if (ImGui::SmallButton("禁用")) {
            if (c.trigger_vk != 0) {
                c.trigger_vk = 0;
                changed = true;
            }
        }
    }
    ImGui::TextDisabled("默认 XBUTTON2（鼠标侧键 2 / Mouse5）；按住期间才输出");

    ImGui::SeparatorText("检测 / 模型（一般无需修改）");
    if (ImGui::CollapsingHeader("展开检测与模型设置")) {
        changed |= input_text("模型路径", c.model_path);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("相对 exe 目录或绝对路径；修改后自动重建推理会话");
        changed |= ImGui::Checkbox("输入保留 0..255（不除以 255）", &c.input_255);
        static const char* const kProviders[] = {"auto（DirectML 优先，失败回退 CPU）",
                                                 "directml", "cpu"};
        static const char* const kProviderValues[] = {"auto", "directml", "cpu"};
        {
            int cur = 0;
            for (int i = 0; i < 3; ++i) {
                if (c.provider == kProviderValues[i]) cur = i;
            }
            if (ImGui::Combo("执行提供者", &cur, kProviders, 3)) {
                c.provider = kProviderValues[cur];
                changed = true;
            }
        }
        changed |= input_int_clamped("DirectML 设备序号", c.dml_device_id, 0, 16);
        changed |= slider_percent("检测置信度", c.conf_threshold, 5.0f, 95.0f);
        ImGui::TextDisabled("26s 模型建议 25–35%%：15%% 会把低分误检算进来。");
        if (ImGui::SmallButton("用推荐值 30%")) {
            c.conf_threshold = 0.30;
            changed = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("重复框去重 0.65；640 模型 NMS 0.45。");
        if (!st.model_classes.empty()) {
            ImGui::TextDisabled("模型内嵌类别：%s", st.model_classes.c_str());
        }
    }
    return changed;
}

bool draw_tab_strafe(OverlayApp& app, const engine::Status& st) {
    bool changed = false;
    config::AppConfig& c = app.cfg;

    changed |= ImGui::Checkbox("启用身法（物理 WASD/Space → cfg 键 + 按住 Space 的 Lurch 脉冲）",
                               &c.strafe_enabled);
    ImGui::TextDisabled("物理 W/A/S/D → cfg 四向键，Space → cfg 跳跃键并在按住时脉冲移动键；");
    ImGui::TextDisabled("物理键照常直达游戏；相反方向同时按下直接取并集（已删除 SOCD 冲突消解）。");

    ImGui::SeparatorText("autoexec.cfg");
    changed |= input_text("配置文件路径", c.strafe_cfg_path, 400);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("相对 exe 目录或绝对路径；键位映射的唯一真源");
    if (ImGui::Button("重新解析")) {
        app.engine->set_config(app.cfg);  // 让引擎先看到最新路径
        app.engine->request_strafe_reload();
    }
    ImGui::SameLine();
    if (st.strafe_error.empty()) {
        ImGui::TextDisabled("已加载 %d 条键位映射", st.keymap_bindings);
    } else {
        ImGui::TextColored(kTextBad, "解析失败");
    }
    if (!st.strafe_error.empty()) ImGui::TextWrapped("%s", st.strafe_error.c_str());
    ImGui::TextDisabled("仅重映射 autoexec.cfg 中的 bind/unbind；combos 与 MWHEEL 键保留显示但不可注入");

    ImGui::Spacing();
    if (ImGui::CollapsingHeader(
            format("高级：过渡 %dms · Lurch %d/%dms · TJ %d/%dms###strafe_advanced",
                   c.transition_ms, c.lurch_down_ms, c.lurch_up_ms, c.turbo_jump_down_ms,
                   c.turbo_jump_up_ms)
                .c_str())) {
        ImGui::TextDisabled("方向集合变化时先输出「旧 ∪ 新」过渡方向，持续 transition_ms 后稳定到新集合；");
        ImGui::TextDisabled("0 = 关闭（瞬时切换）。只影响移动键，JUMP / Turbo Jump 节奏独立。");
        changed |= ImGui::SliderInt("方向过渡 transition_ms", &c.transition_ms,
                                    config::kTransitionMsMin, config::kTransitionMsMax, "%d ms");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("0–200 ms，默认 50 ms。W→A 先输出 WA（cfg 对角键）再稳定到 A；\n"
                              "抬起同样过渡；过渡中再次变化会立即重置计时，不排队。");
        }
        ImGui::Spacing();
        ImGui::TextDisabled("Lurch：所有方向共用同一节奏，切换方向不重置 Space 脉冲相位。");
        changed |= ImGui::SliderInt("Lurch 按下 lurch_down_ms", &c.lurch_down_ms,
                                    config::kLurchMsMin, config::kLurchMsMax, "%d ms");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("5–100 ms，默认 30 ms。按住 Space 时移动键的按下时长。");
        }
        changed |= ImGui::SliderInt("Lurch 抬起 lurch_up_ms", &c.lurch_up_ms,
                                    config::kLurchMsMin, config::kLurchMsMax, "%d ms");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("5–100 ms，默认 20 ms。相邻两次 Lurch 移动脉冲之间的抬起时长。");
        }
        ImGui::Spacing();
        ImGui::TextDisabled("Turbo Jump：按住 Space 时 J 的连发节奏（过渡变化不会打断 J 状态机）。");
        changed |= ImGui::SliderInt("TJ 按下 turbo_jump_down_ms", &c.turbo_jump_down_ms,
                                    config::kTurboJumpMsMin, config::kTurboJumpMsMax, "%d ms");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("5–100 ms，默认 13 ms。连发时 J 每次按下的时长。");
        }
        changed |= ImGui::SliderInt("TJ 抬起 turbo_jump_up_ms", &c.turbo_jump_up_ms,
                                    config::kTurboJumpMsMin, config::kTurboJumpMsMax, "%d ms");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("5–100 ms，默认 11 ms。连发时 J 每次抬起的时长。");
        }
        changed |= ImGui::SliderInt("TJ 启动 delay", &c.turbo_jump_start_delay_ms,
                                    config::kTurboJumpStartDelayMsMin,
                                    config::kTurboJumpStartDelayMsMax, "%d ms");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("50–500 ms，默认 150 ms（turbo_jump_start_delay_ms）：\n"
                              "按下 Space 后先保持 J 的时间，保证轻点也是一次完整跳跃。");
        }
        if (ImGui::SmallButton("恢复默认节奏")) {
            c.transition_ms = config::kTransitionMsDefault;
            c.lurch_down_ms = config::kLurchDownMsDefault;
            c.lurch_up_ms = config::kLurchUpMsDefault;
            c.turbo_jump_down_ms = config::kTurboJumpDownMsDefault;
            c.turbo_jump_up_ms = config::kTurboJumpUpMsDefault;
            c.turbo_jump_start_delay_ms = config::kTurboJumpStartDelayMsDefault;
            changed = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("50 / 30·20 / 13·11 / 启动 150 ms");
    }

    ImGui::SeparatorText("键位 → 方向映射表");
    const apex::KeyMap km = app.engine->keymap();
    if (km.vk_to_dirs.empty()) {
        ImGui::TextDisabled("（无映射：检查 autoexec.cfg 的 bind 语句，然后点「重新解析」）");
        return changed;
    }
    const float table_h = std::max(90.0f, ImGui::GetContentRegionAvail().y - 22.0f);
    if (ImGui::BeginTable("##keymap", 3,
                          ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                              ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0.0f, table_h))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("按键", ImGuiTableColumnFlags_WidthFixed, 96.0f);
        ImGui::TableSetupColumn("方向", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("注入键", ImGuiTableColumnFlags_WidthFixed, 96.0f);
        ImGui::TableHeadersRow();
        for (const auto& [vk, dirs] : km.vk_to_dirs) {
            std::string dir_text;
            for (const apex::Direction d : dirs) {
                if (!dir_text.empty()) dir_text += '+';
                dir_text += apex::direction_name(d);
            }
            const int out_vk = km.key_for(dirs);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(strafe::vk_name(vk).c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(dir_text.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(out_vk != 0 ? strafe::vk_name(out_vk).c_str() : "—");
        }
        ImGui::EndTable();
    }
    return changed;
}

bool draw_tab_output(OverlayApp& app, const engine::Status& st) {
    bool changed = false;
    config::AppConfig& c = app.cfg;

    ImGui::SeparatorText("输出后端");
    const bool is_kmnet = (c.output_backend != "sendinput");
    if (ImGui::RadioButton("kmBoxNet 硬件（kmnet，主）", is_kmnet)) {
        if (!is_kmnet) {
            c.output_backend = "kmnet";
            changed = true;
        }
    }
    if (ImGui::RadioButton("SendInput 软件注入（sendinput，备用）", !is_kmnet)) {
        if (is_kmnet) {
            c.output_backend = "sendinput";
            changed = true;
        }
    }
    ImGui::TextDisabled("无双机模式；切换后台自动初始化新后端并关闭旧后端");

    ImGui::SeparatorText("kmBoxNet 设备");
    changed |= input_text("设备 IP", c.kmnet_ip, 64);
    changed |= input_int_clamped("设备端口", c.kmnet_port, 1, 65535);
    changed |= input_text("连接码 MAC（8 位十六进制）", c.kmnet_mac, 16);
    ImGui::TextDisabled("设备 IP 变更在停止输入约 0.4s 后生效；无设备时后台每秒自动重连");

    ImGui::SeparatorText("连接状态");
    ImGui::Text("当前后端：%s", st.backend_kind.empty() ? "—" : st.backend_kind.c_str());
    ImGui::SameLine();
    ImGui::TextColored(st.backend_ready ? kTextGood : kTextWarn, "%s",
                       st.backend_ready ? "● 已就绪" : "● 未就绪");
    if (!st.backend_status.empty()) ImGui::TextWrapped("%s", st.backend_status.c_str());
    if (!st.backend_error.empty()) ImGui::TextColored(kTextBad, "错误：");
    if (!st.backend_error.empty()) ImGui::TextWrapped("%s", st.backend_error.c_str());
    return changed;
}

bool draw_tab_status(OverlayApp& app, const engine::Status& st) {
    bool changed = false;
    config::AppConfig& c = app.cfg;

    ImGui::SeparatorText("运行状态");
    const float s = app.applied_ui_scale * app.dpi_scale;
    if (ImGui::BeginTable("##status_kv", 2,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp |
                              ImGuiTableFlags_NoSavedSettings | ImGuiTableFlags_BordersInnerV)) {
        ImGui::TableSetupColumn("项目", ImGuiTableColumnFlags_WidthFixed, 86.0f * s);
        ImGui::TableSetupColumn("值", ImGuiTableColumnFlags_WidthStretch);
        auto kv = [](const char* key, const std::string& value) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", key);
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s", value.c_str());
        };
        // 固定 N 行高度的值单元格：内容长短、目标有效/无效切换都不改变行高，下方控件不会抖动。
        auto kv_lines = [](const char* key, const std::string& value, int lines) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", key);
            ImGui::TableNextColumn();
            const float body_h =
                ImGui::GetTextLineHeightWithSpacing() * static_cast<float>(lines);
            ImGui::PushID(key);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::BeginChild("##kv_fixed", ImVec2(0.0f, body_h), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                  ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoInputs);
            ImGui::TextWrapped("%s", value.c_str());
            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopID();
        };
        kv("引擎", st.running ? "运行中" : "已停止");
        kv("FPS / 推理", format("%.1f fps · %.2f ms/帧", st.fps, st.inference_ms));
        if (st.model_ready) {
            kv("执行提供者", st.provider.empty() ? std::string("就绪") : st.provider);
        } else {
            kv("执行提供者", "模型未就绪");
        }
        if (!st.model_error.empty()) kv("模型错误", st.model_error);
        if (!st.fallback_reason.empty()) kv("回退原因", st.fallback_reason);
        if (!st.output_layout.empty()) kv("输出布局", st.output_layout);
        kv("抓屏", st.capture_active ? st.capture_mode
                                     : (st.capture_mode.empty() ? std::string("—") : st.capture_mode));
        {
            // 检测区域行固定 2 行：语义=参数值边长（ROI），右侧显示派生吸附半径/边距与实际抓取尺寸。
            // 固定行高避免目标/抓屏状态变化导致下方控件抖动。
            const int cfg_roi = std::clamp(c.roi_side_px, apex::kRoiSideMinPx, apex::kRoiSideMaxPx);
            const int cfg_margin = apex::roi_side_margin_px(cfg_roi);
            const int cfg_radius = static_cast<int>(apex::roi_derived_aim_radius_px(cfg_roi));
            std::string region_text =
                format("ROI 配置 %dpx → 吸附半径 %dpx · 边距 %dpx\n", cfg_roi, cfg_radius,
                       cfg_margin);
            if (st.capture_active && st.frame_width > 0) {
                region_text += format("实际 %dx%d · 有效半径 %dpx · 客户区 %dx%d", st.frame_width,
                                      st.frame_height, st.aim_radius_px, st.frame_client_width,
                                      st.frame_client_height);
            } else {
                region_text += "实际 — · 客户区 —";
            }
            kv_lines("检测区域", region_text, 2);
        }
        {
            // DPI 诊断三件套（固定 2 行）：进程 awareness、dpi_scale、客户区（物理像素）。
            // 1080p@125% 若误为 DPI unaware，这里会看到 1536x864 而不是 1920x1080。
            const std::string awareness =
                app.dpi_awareness.empty() ? dpi::window_awareness_name(app.hwnd) : app.dpi_awareness;
            RECT win_rc{};
            RECT client_rc{};
            GetWindowRect(app.hwnd, &win_rc);
            GetClientRect(app.hwnd, &client_rc);
            const int win_w = win_rc.right - win_rc.left;
            const int win_h = win_rc.bottom - win_rc.top;
            const int client_w = client_rc.right - client_rc.left;
            const int client_h = client_rc.bottom - client_rc.top;
            std::string dpi_text =
                format("感知 %s · dpi_scale %.3f\n", awareness.c_str(), app.dpi_scale);
            dpi_text += format("窗口 %dx%d · 客户区 %dx%d · 界面 %.2f×%s", win_w, win_h, client_w,
                               client_h, app.applied_ui_scale,
                               app.layout_shrunk ? "（工作区不足，已收缩）" : "");
            kv_lines("DPI", dpi_text, 2);
        }
        if (!st.capture_error.empty()) kv("抓屏信息", st.capture_error);
        kv("检测 / 触发", format("区域内 %d 个检测 · 触发键%s", st.detection_count,
                                 st.trigger_down ? "按住" : "松开"));
        kv_lines("检出类别", st.detection_class_summary.empty() ? std::string("—")
                                                              : st.detection_class_summary,
                 1);
        {
            // “当前目标”固定占 2 行：有/无目标、数值位数变化都不影响行高。
            // 第一行：类别 + 框位置/分数；第二行：距离 + 磁性/吸力 + 瞄点部位。
            std::string target_text;
            if (st.target_valid) {
                const std::string cls =
                    st.target_class_name.empty()
                        ? ("类别#" + std::to_string(st.target_class_id))
                        : (st.target_class_name + "(#" + std::to_string(st.target_class_id) + ")");
                target_text =
                    format("类别 %s · 框 (%.0f, %.0f) · 分数 %.2f\n距离 %.0f px · 磁性 %.0f%% · 吸力 %.1f px/帧 · %s",
                           cls.c_str(), st.target_cx, st.target_cy, st.target_score,
                           st.target_distance, st.target_magnetic * 100.0f, st.target_strength,
                           st.target_head ? "头部" : "胸部");
            } else {
                target_text =
                    st.trigger_down
                        ? (st.aim_candidates > 0 ? std::string("无（触发中，无满足类别/FOV 的可用目标）")
                                                 : std::string("无（FOV 内无允许类别的目标）"))
                        : std::string("无（未按住触发键）");
            }
            kv_lines("当前目标", target_text, 2);
            // 瞄点行始终存在（无目标时显示 —），避免目标出现/消失时增减一行导致下方控件跳动。
            kv("瞄点", st.target_valid ? format("(%.0f, %.0f)", st.target_aim_x, st.target_aim_y)
                                       : std::string("—"));
        }
        {
            // 吸附状态：固定 1 行，显示吸附中/待机、候选目标数（当前类别、FOV 内）与磁性强度。
            std::string aim_text;
            if (st.aim_magnetic) {
                aim_text = format("吸附中 · 候选 %d · 磁性 %.0f%%", st.aim_candidates,
                                  st.target_magnetic * 100.0f);
            } else if (st.trigger_down) {
                aim_text = format("已触发 · 候选 %d · 无有效吸力", st.aim_candidates);
            } else {
                aim_text = format("待机（未按住触发键）· 候选 %d", st.aim_candidates);
            }
            kv_lines("吸附状态", aim_text, 1);
        }
        {
            std::string sent = format("瞄准 %.2f, %.2f px · 发送 (%d, %d)", st.delta_dx, st.delta_dy,
                                      st.sent_dx, st.sent_dy);
            if (st.sent_dx != 0 || st.sent_dy != 0) sent += st.output_ok ? " 成功" : " 失败";
            kv("位移", sent);
        }
        {
            std::string dirs;
            for (const apex::Direction d : st.strafe_directions) {
                if (!dirs.empty()) dirs += '+';
                dirs += apex::direction_name(d);
            }
            std::string keys;
            for (const int vk : st.strafe_injected_keys) {
                if (!keys.empty()) keys += ',';
                keys += strafe::vk_name(vk);
            }
            const char* lurch = "未触发";
            if (st.strafe_lurch_active) {
                lurch = st.strafe_lurch_phase_down ? "按下" : "抬起";
            }
            const char* jump_auto = "未触发";
            if (st.strafe_turbo_jump_active) {
                jump_auto = st.strafe_turbo_jump_phase_down ? "J 按下" : "J 抬起";
            }
            const char* transition = st.strafe_transition_active ? "过渡中" : "稳定";
            // 固定 4 行：参数摘要、方向/注入键、Lurch/Turbo Jump 状态变化都不改变行高。
            kv_lines("身法",
                     format("%s · 方向 %s · 注入键 %s · %s\n"
                            "过渡 %dms · Lurch %d/%dms\n"
                            "TJ %d/%dms · 启动 %dms · 钩子 %s\n"
                            "Lurch %s · 连发jump %s",
                            st.strafe_enabled ? "启用" : "关闭",
                            dirs.empty() ? "—" : dirs.c_str(),
                            keys.empty() ? "—" : keys.c_str(), transition, c.transition_ms,
                            c.lurch_down_ms, c.lurch_up_ms, c.turbo_jump_down_ms,
                            c.turbo_jump_up_ms, c.turbo_jump_start_delay_ms,
                            st.hook_active ? "已安装" : "未安装", lurch, jump_auto),
                     4);
        }
        if (!st.strafe_error.empty()) kv("身法信息", st.strafe_error);
        kv("输出后端", format("%s · %s", st.backend_kind.empty() ? "—" : st.backend_kind.c_str(),
                              st.backend_ready ? "已就绪" : "未就绪"));
        if (!st.backend_status.empty()) kv("后端状态", st.backend_status);
        if (!st.backend_error.empty()) kv("后端错误", st.backend_error);
        ImGui::EndTable();
    }

    ImGui::SeparatorText("叠加层");
    if (slider_float("界面缩放", c.ui_scale, 0.5f, 3.0f, "%.2f")) {
        app.pending_ui_scale = static_cast<float>(std::clamp(c.ui_scale, 0.5, 3.0));
        changed = true;
    }
    ImGui::TextDisabled("实际生效 %.2f×（DPI %.2f × 界面缩放 %.2f%s）", app.applied_ui_scale,
                        app.dpi_scale, c.ui_scale, app.layout_shrunk ? "；工作区不足已收缩" : "");
    ImGui::AlignTextToFramePadding();
    ImGui::Text("显隐热键：");
    ImGui::SameLine();
    ImGui::TextColored(kTextAccent, "%s", strafe::vk_name(c.overlay_hotkey_vk).c_str());
    ImGui::SameLine();
    if (app.capture == CaptureTarget::Hotkey) {
        ImGui::TextColored(kTextWarn, "请按下新热键… (ESC 取消)");
    } else {
        if (ImGui::SmallButton("修改显隐热键")) begin_capture(app, CaptureTarget::Hotkey);
        ImGui::SameLine();
        if (ImGui::SmallButton("恢复 INSERT")) {
            if (c.overlay_hotkey_vk != VK_INSERT) {
                c.overlay_hotkey_vk = VK_INSERT;
                changed = true;
            }
        }
    }
    ImGui::TextDisabled("%s", st.overlay_visible ? "叠加层显示中" : "叠加层已隐藏");
    ImGui::TextDisabled("中文字体：%s", app.font_name.c_str());
    ImGui::TextDisabled("呈现：%s · 透明：逐像素 Alpha", app.present_mode.c_str());
    if (!app.d3d_error.empty()) ImGui::TextColored(kTextBad, "D3D11：%s", app.d3d_error.c_str());
    ImGui::TextWrapped("配置文件：%s", app.config_path.c_str());

    // ---- 帧耗时：上一帧各阶段 + 最近一个完整统计秒的 avg/max 与渲染 FPS（数据来自渲染线程发布的原子快照） ----
    ImGui::SeparatorText("帧耗时");
    {
        const FrameTimingShared& tm = app.timing;
        const unsigned long long win_frames = tm.window_frames.load(std::memory_order_relaxed);
        const double fps = tm.window_fps.load(std::memory_order_relaxed);
        ImGui::Text("渲染 FPS：%.1f（最近 1 秒 %llu 帧，上限 60）", fps, win_frames);
        if (ImGui::BeginTable("##frame_timing", 4,
                              ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp |
                                  ImGuiTableFlags_NoSavedSettings | ImGuiTableFlags_BordersInnerV)) {
            ImGui::TableSetupColumn("阶段", ImGuiTableColumnFlags_WidthFixed, 148.0f * s);
            ImGui::TableSetupColumn("上一帧", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("1s 平均", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("1s 最大", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();
            for (int i = 0; i < kStageCount; ++i) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(kStageInfo[i].label);
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", tm.last_ms[i].load(std::memory_order_relaxed));
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", tm.window_avg_ms[i].load(std::memory_order_relaxed));
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", tm.window_max_ms[i].load(std::memory_order_relaxed));
            }
            ImGui::EndTable();
        }
        ImGui::TextDisabled("单位 ms。上一帧 = 刚渲染完的一帧；1s 列 = 最近完整统计秒。");
        ImGui::TextDisabled("限流 60 FPS（预算 16.67ms）；主动耗时合计不含 Sleep/限流。");
        ImGui::TextDisabled("帧间隔 = 主动耗时 + Sleep/限流 ≈ 1000/FPS。");
        ImGui::TextDisabled("聚合日志：_scratch/frame_timing.log");
    }

    // ---- 推理管线：aim 线程最近 ~1 秒窗口各阶段平均耗时与推理 FPS（独立于上面的渲染线程） ----
    ImGui::SeparatorText("推理管线（AI 线程）");
    {
        if (st.ai_frames <= 0 && st.ai_fps <= 0.0) {
            ImGui::TextDisabled("尚无推理数据（等待模型就绪 / Apex 窗口 / 首帧）");
        } else {
            ImGui::Text("推理 FPS：目标 %d · 实际 %.1f（3 秒滑动 %.1f · 1 秒 %d 帧）· 整帧间隔 %.2f ms",
                        st.ai_target_fps, st.ai_fps, st.ai_fps_stable, st.ai_frames,
                        st.ai_interval_ms);
            if (st.model_ready) {
                ImGui::SameLine();
                ImGui::TextColored(kTextAccent, " · %s · 输入 %d", st.provider.c_str(),
                                   st.ai_model_size);
            }
            struct AiTimingRow {
                const char* label;
                double ms;
            };
            const AiTimingRow rows[] = {
                {"等待新帧（无新帧时复用旧帧）", st.ai_wait_ms},
                {"预处理 letterbox+缩放", st.ai_preprocess_ms},
                {"推理 Run", st.ai_run_ms},
                {"输出解码", st.ai_decode_ms},
                {"后处理 过滤+NMS", st.ai_post_ms},
                {"瞄准 + 输出", st.ai_aim_ms},
                {"目标帧率限速等待", st.ai_pace_ms},
                {"其他循环开销", st.ai_other_ms},
            };
            if (ImGui::BeginTable("##ai_timing", 3,
                                  ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp |
                                      ImGuiTableFlags_NoSavedSettings |
                                      ImGuiTableFlags_BordersInnerV)) {
                ImGui::TableSetupColumn("阶段", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("平均 ms", ImGuiTableColumnFlags_WidthFixed, 92.0f * s);
                ImGui::TableSetupColumn("占整帧", ImGuiTableColumnFlags_WidthFixed, 78.0f * s);
                ImGui::TableHeadersRow();
                for (const AiTimingRow& row : rows) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(row.label);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.3f", row.ms);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.1f%%",
                                st.ai_interval_ms > 0.0 ? 100.0 * row.ms / st.ai_interval_ms : 0.0);
                }
                ImGui::EndTable();
            }
        }
        ImGui::TextDisabled("单位 ms；最近完整 ~1 秒窗口平均。上表为 aim 线程主动阶段（含目标帧率限速），合计≈整帧间隔。");
        ImGui::TextDisabled("日志：_scratch/ai_timing.log（每行含各阶段 avg/max、抓屏分段与目标/实际 FPS）。");

        // ---- 抓屏分段（独立线程）：固定 6 行 + 固定 1 行复用统计；零拷贝路径的 gpu_copy/map_wait/memcpy 恒为 0 ----
        ImGui::Spacing();
        ImGui::SeparatorText("抓屏分段（抓屏线程，与推理并行）");
        {
            const char* path = st.ai_cap_path.empty() ? "—" : st.ai_cap_path.c_str();
            ImGui::Text("路径：%s · 合计 %.2f ms/帧 · 覆盖丢弃旧帧 %llu", path,
                        st.ai_acquire_ms, st.ai_capture_dropped);
            if (st.ai_zero_copy) {
                ImGui::SameLine();
                ImGui::TextColored(kTextAccent, " · 零拷贝（无 staging/CPU 拷贝）");
            }
            ImGui::Text("复用旧帧：%llu 次/窗口 · 平均帧龄 %.1f ms（无新帧时沿用上一帧，不等待）",
                        st.ai_cap_reused, st.ai_cap_reuse_age_ms);
            struct CapTimingRow {
                const char* label;
                double ms;
            };
            const CapTimingRow cap_rows[] = {
                {"等新帧 frame_wait", st.ai_cap_frame_wait_ms},
                {"GPU 拷贝提交 gpu_copy", st.ai_cap_gpu_copy_ms},
                {"Map 等待回读 map_wait", st.ai_cap_map_wait_ms},
                {"CPU 拷贝 memcpy", st.ai_cap_memcpy_ms},
                {"GPU 预处理 compute", st.ai_cap_gpu_preprocess_ms},
                {"抓屏合计 acquire", st.ai_acquire_ms},
            };
            if (ImGui::BeginTable("##cap_timing", 2,
                                  ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp |
                                      ImGuiTableFlags_NoSavedSettings |
                                      ImGuiTableFlags_BordersInnerV)) {
                ImGui::TableSetupColumn("阶段", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("平均 ms", ImGuiTableColumnFlags_WidthFixed, 92.0f * s);
                ImGui::TableHeadersRow();
                for (const CapTimingRow& row : cap_rows) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(row.label);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.3f", row.ms);
                }
                ImGui::EndTable();
            }
            ImGui::TextDisabled("AcquireNextFrame：调用 %llu 次 · 超时 %llu · 仅光标 %llu（最近 1 秒窗口）",
                                st.ai_cap_attempts, st.ai_cap_timeouts, st.ai_cap_cursor_only);
            if (!st.ai_gpu_note.empty()) {
                ImGui::TextColored(kTextWarn, "零拷贝说明：%s", st.ai_gpu_note.c_str());
            }
            if (!st.ai_capture_env.empty()) {
                ImGui::TextWrapped("抓屏环境：%s", st.ai_capture_env.c_str());
            }
        }
    }
    return changed;
}

void save_config(OverlayApp& app) {
    config::AppConfig sanitized = app.cfg;
    config::clamp(sanitized);
    std::string err;
    if (config::save_app_config(sanitized, err)) {
        app.cfg = sanitized;
        app.engine->set_config(app.cfg);
        app.dirty = false;
        app.message = "已保存 config.json";
        app.message_error = false;
        app.pending_ui_scale = static_cast<float>(std::clamp(app.cfg.ui_scale, 0.5, 3.0));
    } else {
        app.message = "保存失败：" + err;
        app.message_error = true;
    }
}

void draw_overlay(OverlayApp& app) {
    engine::Engine& eng = *app.engine;
    const engine::Status st = eng.status();
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiStyle& style = ImGui::GetStyle();

    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    const ImGuiWindowFlags root_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus |
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoNav |
        ImGuiWindowFlags_NoCollapse;
    ImGui::Begin("##apex_overlay_root", nullptr, root_flags);

    const ImVec2 win_pos = ImGui::GetWindowPos();
    const ImVec2 win_size = ImGui::GetWindowSize();
    const float content_left = win_pos.x + style.WindowPadding.x;
    const float content_right = win_pos.x + win_size.x - style.WindowPadding.x;
    const float content_bottom = win_pos.y + win_size.y - style.WindowPadding.y;
    const float header_y = win_pos.y + style.WindowPadding.y;
    const float header_h = ImGui::GetFrameHeight();

    // ---- 标题栏（自绘）：APEX HELPER + 拖动区 + 隐藏/退出按钮 ----
    {
        const float exit_w = ImGui::CalcTextSize("退出").x + style.FramePadding.x * 2.0f;
        const float hide_w = ImGui::CalcTextSize("隐藏").x + style.FramePadding.x * 2.0f;
        const float exit_x = content_right - exit_w;
        const float hide_x = exit_x - style.ItemSpacing.x - hide_w;

        ImGui::SetCursorScreenPos(ImVec2(exit_x, header_y));
        if (ImGui::Button("退出", ImVec2(exit_w, header_h))) app.done = true;
        ImGui::SetCursorScreenPos(ImVec2(hide_x, header_y));
        if (ImGui::Button("隐藏", ImVec2(hide_w, header_h))) eng.set_overlay_visible(false);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 title_size = ImGui::CalcTextSize("APEX HELPER");
        dl->AddText(ImVec2(content_left + 2.0f, header_y + (header_h - title_size.y) * 0.5f),
                    IM_COL32(140, 190, 255, 255), "APEX HELPER");

        const float drag_x0 = content_left + title_size.x + 18.0f;
        const float drag_x1 = hide_x - style.ItemSpacing.x;
        if (drag_x1 > drag_x0 + 8.0f) {
            ImGui::SetCursorScreenPos(ImVec2(drag_x0, header_y));
            ImGui::InvisibleButton("##title_drag", ImVec2(drag_x1 - drag_x0, header_h));
            if (ImGui::IsItemActivated()) SetCapture(app.hwnd);
            if (ImGui::IsItemActive()) {
                const ImVec2 delta = io.MouseDelta;
                if (delta.x != 0.0f || delta.y != 0.0f) {
                    RECT rc{};
                    GetWindowRect(app.hwnd, &rc);
                    const int w = rc.right - rc.left;
                    const int h = rc.bottom - rc.top;
                    const int nx = rc.left + static_cast<int>(std::lround(delta.x));
                    const int ny = rc.top + static_cast<int>(std::lround(delta.y));
                    // 拖动过程中实时按目标显示器工作区 clamp，窗口不会拖出屏幕（含多屏不同尺寸）。
                    const RECT work = work_area_for_point(nx + w / 2, ny + h / 2);
                    const ui_layout::Placement p =
                        ui_layout::place_in_work_area(nx, ny, w, h, to_layout_rect(work));
                    SetWindowPos(app.hwnd, nullptr, p.x, p.y, 0, 0,
                                 SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
                }
            }
            if (ImGui::IsItemDeactivated()) {
                ReleaseCapture();
                // 拖动结束再兜底 clamp 一次（快速甩动/期间显示器或分辨率变化）。
                clamp_window_to_work_area(app);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("按住拖动叠加层");
        }
    }

    // ---- 分页 ----
    const float footer_h = ImGui::GetFrameHeight();
    const float footer_y = content_bottom - footer_h;
    bool changed = false;

    ImGui::SetCursorScreenPos(ImVec2(content_left, header_y + header_h + style.ItemSpacing.y));
    if (ImGui::BeginTabBar("##tabs", ImGuiTabBarFlags_None)) {
        const float body_h_min = 48.0f * app.applied_ui_scale * app.dpi_scale;
        auto body_height = [&]() {
            return std::max(body_h_min, footer_y - style.ItemSpacing.y - ImGui::GetCursorScreenPos().y);
        };

        if (ImGui::BeginTabItem("瞄准")) {
            ImGui::BeginChild("##tab_aim", ImVec2(0.0f, body_height()), ImGuiChildFlags_Borders);
    changed |= draw_tab_aim(app, st);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("身法")) {
            ImGui::BeginChild("##tab_strafe", ImVec2(0.0f, body_height()), ImGuiChildFlags_Borders);
            changed |= draw_tab_strafe(app, st);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("输出")) {
            ImGui::BeginChild("##tab_output", ImVec2(0.0f, body_height()), ImGuiChildFlags_Borders);
            changed |= draw_tab_output(app, st);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("状态")) {
            ImGui::BeginChild("##tab_status", ImVec2(0.0f, body_height()), ImGuiChildFlags_Borders);
            changed |= draw_tab_status(app, st);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    // ---- 底栏：保存配置 + 未保存提示 / 结果消息 ----
    ImGui::SetCursorScreenPos(ImVec2(content_left, footer_y));
    const float save_w = ImGui::CalcTextSize("保存配置").x + style.FramePadding.x * 2.0f + 12.0f;
    if (ImGui::Button("保存配置", ImVec2(save_w, footer_h))) save_config(app);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if (app.dirty) {
        ImGui::TextColored(kTextWarn, "● 有未保存的修改");
    } else if (!app.message.empty()) {
        ImGui::TextColored(app.message_error ? kTextBad : kTextGood, "%s", app.message.c_str());
    } else {
        ImGui::TextDisabled("INSERT 显隐");
    }

    ImGui::End();
    ImGui::PopStyleVar();

    // 控件改动即时生效：写入引擎配置快照（引擎内部 clamp）；下次「保存配置」才落盘。
    if (changed) {
        eng.set_config(app.cfg);
        app.dirty = true;
        app.message.clear();
    }
}

// ------------------------------------------------------------------ 帧渲染 / 状态同步
// 把最终 BGRA 画面经 UpdateLayeredWindow(ULW_ALPHA) 提交给窗口：
// 同时完成显示与逐像素 Alpha 命中测试（不透明像素可点击，全透明像素穿透）。
// 各阶段耗时写入调用方传入的 FrameTimes（局部结构，无堆分配）；睡眠/限流不在此函数内。
void render_frame(OverlayApp& app, FrameTimes& times) {
    Clock::time_point t = Clock::now();
    ImGui_ImplWin32_NewFrame();
    ImGui_ImplDX11_NewFrame();
    ImGui::NewFrame();
    Clock::time_point t2 = Clock::now();
    times.ms[kStageNewFrame] = ms_between(t, t2);
    t = t2;

    draw_overlay(app);
    t2 = Clock::now();
    times.ms[kStageUiBuild] = ms_between(t, t2);
    t = t2;

    ImGui::Render();
    t2 = Clock::now();
    times.ms[kStageImGuiRender] = ms_between(t, t2);
    t = t2;

    if (app.context == nullptr || app.rtv == nullptr || app.target == nullptr || app.staging == nullptr ||
        app.dib_dc == nullptr || app.dib_bits == nullptr) {
        return;
    }

    const float clear_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    app.context->OMSetRenderTargets(1, &app.rtv, nullptr);
    app.context->ClearRenderTargetView(app.rtv, clear_color);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    t2 = Clock::now();
    times.ms[kStageD3dDraw] = ms_between(t, t2);
    t = t2;

    app.context->CopyResource(app.staging, app.target);
    t2 = Clock::now();
    times.ms[kStageCopy] = ms_between(t, t2);
    t = t2;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    const HRESULT hr = app.context->Map(app.staging, 0, D3D11_MAP_READ, 0, &mapped);
    t2 = Clock::now();
    times.ms[kStageMap] = ms_between(t, t2);
    t = t2;
    if (FAILED(hr)) {
        if (app.device->GetDeviceRemovedReason() != S_OK) rebuild_device(app);
        return;
    }
    const UINT row_bytes = app.width * 4u;
    auto* dst = static_cast<BYTE*>(app.dib_bits);
    const auto* src = static_cast<const BYTE*>(mapped.pData);
    if (row_bytes == mapped.RowPitch) {
        std::memcpy(dst, src, static_cast<size_t>(row_bytes) * app.height);
    } else {
        for (UINT y = 0; y < app.height; ++y) {
            std::memcpy(dst + static_cast<size_t>(y) * row_bytes,
                        src + static_cast<size_t>(y) * mapped.RowPitch, row_bytes);
        }
    }
    t2 = Clock::now();
    times.ms[kStageDibCopy] = ms_between(t, t2);
    t = t2;

    app.context->Unmap(app.staging, 0);
    t2 = Clock::now();
    times.ms[kStageUnmap] = ms_between(t, t2);
    t = t2;

    // ImGui DX11 后端以 (SRC_ALPHA, INV_SRC_ALPHA) 混合颜色、以 (ONE, INV_SRC_ALPHA) 混合 Alpha，
    // 且本程序以 (0,0,0,0) 清屏：渲染结果天然是预乘 Alpha，与 ULW_ALPHA + AC_SRC_ALPHA 的输入一致，
    // 无需再做预乘换算。
    RECT rc{};
    if (!GetWindowRect(app.hwnd, &rc)) return;
    POINT dst_pos{rc.left, rc.top};
    POINT src_pos{0, 0};
    SIZE size{static_cast<LONG>(app.width), static_cast<LONG>(app.height)};
    BLENDFUNCTION blend{};
    blend.BlendOp = AC_SRC_OVER;
    blend.BlendFlags = 0;
    blend.SourceConstantAlpha = 255;
    blend.AlphaFormat = AC_SRC_ALPHA;
    if (!UpdateLayeredWindow(app.hwnd, nullptr, &dst_pos, &size, app.dib_dc, &src_pos, 0, &blend, ULW_ALPHA)) {
        app.d3d_error = "UpdateLayeredWindow 失败，GetLastError=" + std::to_string(GetLastError());
    } else if (app.d3d_error.rfind("UpdateLayeredWindow", 0) == 0) {
        app.d3d_error.clear();
    }
    t2 = Clock::now();
    times.ms[kStageUlw] = ms_between(t, t2);
}

void sync_runtime_state(OverlayApp& app) {
    engine::Engine& eng = *app.engine;

    // 1) 叠加层显隐（引擎 INSERT 热键 / 界面按钮 -> 窗口样式）
    const bool visible = eng.overlay_visible();
    if (visible != app.applied_visible) {
        app.applied_visible = visible;
        if (visible) {
            SetWindowPos(app.hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                         SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
            ShowWindow(app.hwnd, SW_SHOWNOACTIVATE);
        } else {
            if (app.capture != CaptureTarget::None) finish_capture(app);
            ShowWindow(app.hwnd, SW_HIDE);
        }
    }

    // 2) 热键轮询回退（钩子安装失败时）与按键捕获
    const bool hook_active = eng.status().hook_active;
    if (app.capture == CaptureTarget::None) {
        poll_hotkeys_fallback(app, hook_active);
    } else {
        poll_capture(app);
    }
}

}  // namespace

// ------------------------------------------------------------------ 入口
int run(HINSTANCE instance, engine::Engine& engine, const config::AppConfig& initial_config) {
    // DPI 感知：清单声明 PerMonitorV2，main.cpp 在 engine.start() 之前已做带返回值的运行时兜底
    // （dpi::ensure_per_monitor_v2）。这里不再调用返回 void 的 ImGui 辅助函数，只读取真实 DPI。

    OverlayApp app;
    app.instance = instance;
    app.engine = &engine;
    app.cfg = initial_config;
    app.config_path = config::config_path();
    g_app = &app;

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kWindowClass;
    if (RegisterClassExW(&wc) == 0) {
        g_app = nullptr;
        return 2;
    }

    const float ui_scale = static_cast<float>(std::clamp(app.cfg.ui_scale, 0.5, 3.0));
    int width = static_cast<int>(std::lround(kBaseWidth * ui_scale));
    int height = static_cast<int>(std::lround(kBaseHeight * ui_scale));
    RECT work{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);

    // WS_EX_LAYERED 配合 UpdateLayeredWindow(ULW_ALPHA) 提供逐像素 Alpha 与正确命中测试；
    // 不再调用 SetLayeredWindowAttributes(LWA_COLORKEY)。WS_EX_TOOLWINDOW 不进任务栏/Alt+Tab。
    const DWORD ex_style = WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED;
    app.hwnd = CreateWindowExW(ex_style, kWindowClass, kWindowTitle, WS_POPUP, work.left + 32, work.top + 32,
                               width, height, nullptr, nullptr, instance, nullptr);
    if (app.hwnd == nullptr) {
        UnregisterClassW(kWindowClass, instance);
        g_app = nullptr;
        return 2;
    }
    // 创建窗口后查询真实 DPI（PerMonitorV2 下为物理 DPI，例如 150% -> 1.5），
    // 并按当前显示器工作区适配初始窗口：基准尺寸 × DPI × 界面缩放，超出工作区则等比收缩。
    app.dpi_scale = dpi::scale_for_window(app.hwnd);
    if (!(app.dpi_scale > 0.0f)) app.dpi_scale = 1.0f;
    app.dpi_awareness = dpi::window_awareness_name(app.hwnd);
    {
        const RECT mon_work = work_area_for_window(app.hwnd);
        const ui_layout::FitResult fit = ui_layout::fit_to_work_area(
            app.dpi_scale * ui_scale, kBaseWidth, kBaseHeight, mon_work.right - mon_work.left,
            mon_work.bottom - mon_work.top);
        const ui_layout::Placement p =
            ui_layout::place_in_work_area(work.left + 32, work.top + 32, fit.width, fit.height,
                                          to_layout_rect(mon_work));
        SetWindowPos(app.hwnd, nullptr, p.x, p.y, p.width, p.height,
                     SWP_NOZORDER | SWP_NOACTIVATE);
        app.width = static_cast<UINT>(p.width);
        app.height = static_cast<UINT>(p.height);
    }

    if (!create_d3d(app)) {
        const std::wstring msg = L"初始化 D3D11 离屏渲染失败：\n" +
                                 std::wstring(app.d3d_error.begin(), app.d3d_error.end());
        MessageBoxW(nullptr, msg.c_str(), kWindowTitle, MB_OK | MB_ICONERROR);
        release_render_target(app);
        safe_release(app.context);
        safe_release(app.device);
        DestroyWindow(app.hwnd);
        UnregisterClassW(kWindowClass, instance);
        g_app = nullptr;
        return 3;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // 不写 imgui.ini
    io.LogFilename = nullptr;
    app.base_style = ImGui::GetStyle();
    setup_style(app.base_style);
    ImGui::GetStyle() = app.base_style;
    load_fonts(app);
    ImGui_ImplWin32_Init(app.hwnd);
    ImGui_ImplDX11_Init(app.device, app.context);
    apply_ui_scale(app, ui_scale, app.pending_dpi_anchor, app.pending_dpi_x, app.pending_dpi_y);
    app.pending_dpi_anchor = false;
    app.ui_ready = true;

    // 初始显示状态与引擎一致（引擎启动时 overlay_visible=true）。
    app.applied_visible = engine.overlay_visible();
    if (app.applied_visible) {
        SetWindowPos(app.hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
        ShowWindow(app.hwnd, SW_SHOWNOACTIVATE);
    }

    // 帧耗时日志：句柄常驻，每秒写一行聚合；路径由源文件位置推导到 <repo>/_scratch/frame_timing.log。
    // 首行写启动诊断（DPI awareness/dpi_scale/窗口与客户区尺寸/ROI 与派生吸附半径），便于实机核对。
    std::string startup_line = "# startup: ";
    {
        RECT wr{};
        RECT cr{};
        GetWindowRect(app.hwnd, &wr);
        GetClientRect(app.hwnd, &cr);
        const RECT wa = work_area_for_window(app.hwnd);
        const dpi::RuntimeAwareness& rt = dpi::runtime_awareness();
        startup_line += format(
            "awareness=%s runtime_set=%s(err=%lu) dpi_scale=%.3f ui_scale=%.2f applied=%.2f "
            "window=%dx%d@(%d,%d) client=%dx%d work=(%d,%d)-(%d,%d) roi_side_px=%d "
            "aim_radius=%d margin=%d",
            app.dpi_awareness.c_str(), rt.result.c_str(), rt.error, app.dpi_scale,
            static_cast<double>(app.cfg.ui_scale), static_cast<double>(app.applied_ui_scale),
            static_cast<int>(wr.right - wr.left), static_cast<int>(wr.bottom - wr.top),
            static_cast<int>(wr.left), static_cast<int>(wr.top),
            static_cast<int>(cr.right - cr.left), static_cast<int>(cr.bottom - cr.top), wa.left,
            wa.top, wa.right, wa.bottom, app.cfg.roi_side_px,
            static_cast<int>(apex::roi_derived_aim_radius_px(app.cfg.roi_side_px)),
            apex::roi_side_margin_px(app.cfg.roi_side_px));
    }
    FILE* timing_log = open_frame_timing_log(startup_line);
    FramePacer pacer;
    TimingWindow timing_window;
    timing_window.start = Clock::now();

    while (!app.done) {
        const Clock::time_point frame_start = Clock::now();
        FrameTimes times{};

        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                app.done = true;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (app.done) break;

        sync_runtime_state(app);
        if (!app.applied_visible) {
            // 隐藏时无限流渲染：Sleep(10) 与整次迭代单独记为 idle（不混入渲染帧统计）。
            const Clock::time_point sleep_start = Clock::now();
            times.ms[kStageLoop] = ms_between(frame_start, sleep_start);
            Sleep(10);
            const Clock::time_point sleep_end = Clock::now();
            times.ms[kStageSleep] = ms_between(sleep_start, sleep_end);
            accumulate_idle(timing_window, times.ms[kStageSleep], ms_between(frame_start, sleep_end));
            (void)flush_timing_window_if_due(timing_log, timing_window, app.timing, sleep_end);
            continue;
        }
        if (app.pending_ui_scale > 0.0f) {
            apply_ui_scale(app, app.pending_ui_scale, false, 0, 0);
            app.pending_ui_scale = 0.0f;
        }
        times.ms[kStageLoop] = ms_between(frame_start, Clock::now());

        render_frame(app, times);
        // 主动耗时：循环起点 -> 渲染完成（不含下面的限流等待）。
        const Clock::time_point work_end = Clock::now();
        times.ms[kStageTotal] = ms_between(frame_start, work_end);

        // 60 FPS 上限：以帧起点为基准补齐到 1/60s；超出预算的帧不补睡、不追帧。
        const Clock::time_point deadline =
            frame_start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(kFrameBudgetMs));
        const Clock::time_point wait_start = Clock::now();
        pacer.wait_until(deadline);
        const Clock::time_point frame_end = Clock::now();
        times.ms[kStageSleep] = ms_between(wait_start, frame_end);
        times.ms[kStageInterval] = ms_between(frame_start, frame_end);

        // 发布"上一帧"供状态页读取，再累加进当前统计秒；整秒到点才写日志。
        publish_last_frame(app.timing, times);
        accumulate_frame(timing_window, times);
        (void)flush_timing_window_if_due(timing_log, timing_window, app.timing, frame_end);
    }

    if (timing_log != nullptr) {
        std::fclose(timing_log);
        timing_log = nullptr;
    }

    if (app.capture != CaptureTarget::None) finish_capture(app);

    // 清理（先关 ImGui 后端，再释放 D3D 资源与窗口）。
    g_app = nullptr;
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    release_render_target(app);
    safe_release(app.context);
    safe_release(app.device);
    if (app.hwnd != nullptr) DestroyWindow(app.hwnd);
    UnregisterClassW(kWindowClass, instance);
    return 0;
}

}  // namespace gui
