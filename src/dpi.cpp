#include "dpi.hpp"

namespace dpi {
namespace {

RuntimeAwareness g_runtime;

bool is_per_monitor(DPI_AWARENESS_CONTEXT context) noexcept {
    return AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) != FALSE ||
           AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE) != FALSE;
}

}  // namespace

RuntimeAwareness ensure_per_monitor_v2() noexcept {
    if (g_runtime.attempted) return g_runtime;

    RuntimeAwareness r;
    r.attempted = true;
    SetLastError(0);
    if (SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) != FALSE) {
        r.succeeded = true;
        r.result = "set";
    } else {
        r.error = GetLastError();
        if (is_per_monitor(GetThreadDpiAwarenessContext())) {
            // 清单已把进程设为 PerMonitorV2（或 PerMonitor）：SetProcessDpiAwarenessContext 返回
            // ERROR_ACCESS_DENIED 属正常；这是预期路径，不算失败。
            r.succeeded = true;
            r.already_aware = true;
            r.result = "already-per-monitor";
        } else if (SetProcessDPIAware() != FALSE) {
            // 极端兜底：清单未生效且无法设 PerMonitorV2 时，至少避免 DPI 虚拟化（系统级感知）。
            r.succeeded = true;
            r.result = "fallback-system-aware";
        } else {
            r.result = "failed";
        }
    }
    g_runtime = r;
    return g_runtime;
}

const RuntimeAwareness& runtime_awareness() noexcept { return g_runtime; }

std::string context_name(DPI_AWARENESS_CONTEXT context) noexcept {
    if (context == nullptr) return "UNKNOWN";
    if (AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) {
        return "PER_MONITOR_AWARE_V2";
    }
    if (AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE)) {
        return "PER_MONITOR_AWARE";
    }
    if (AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_SYSTEM_AWARE)) {
        return "SYSTEM_AWARE";
    }
    if (AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_UNAWARE_GDISCALED)) {
        return "UNAWARE_GDISCALED";
    }
    if (AreDpiAwarenessContextsEqual(context, DPI_AWARENESS_CONTEXT_UNAWARE)) {
        return "UNAWARE";
    }
    // 未知上下文：退回粗粒度 awareness 值。
    switch (GetAwarenessFromDpiAwarenessContext(context)) {
        case DPI_AWARENESS_PER_MONITOR_AWARE: return "PER_MONITOR_AWARE(unknown-version)";
        case DPI_AWARENESS_SYSTEM_AWARE: return "SYSTEM_AWARE";
        case DPI_AWARENESS_UNAWARE: return "UNAWARE";
        default: return "UNKNOWN";
    }
}

std::string process_awareness_name() noexcept {
    return context_name(GetThreadDpiAwarenessContext());
}

std::string window_awareness_name(HWND hwnd) noexcept {
    if (hwnd == nullptr || !IsWindow(hwnd)) return process_awareness_name();
    return context_name(GetWindowDpiAwarenessContext(hwnd));
}

float scale_for_window(HWND hwnd) noexcept {
    if (hwnd != nullptr && IsWindow(hwnd)) {
        const UINT dpi = GetDpiForWindow(hwnd);
        if (dpi > 0) return static_cast<float>(dpi) / 96.0f;
    }
    return 1.0f;
}

}  // namespace dpi
