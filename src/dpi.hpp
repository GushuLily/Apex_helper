#pragma once
// DPI 感知辅助（Win32）：
//   - 主路径：exe 清单声明 PerMonitorV2（见 src/apex_helper.manifest，CMake /MANIFESTINPUT 嵌入）；
//   - 兜底：进程启动最早阶段调用 ensure_per_monitor_v2()（checked，失败原因会记录），
//     清单已声明 PerMonitorV2/PerMonitor 时 SetProcessDpiAwarenessContext 可能返回
//     ERROR_ACCESS_DENIED（"已有更高 awareness"），此时按 already_aware 处理，不误报为失败；
//   - 状态页/日志展示当前 awareness 名称与窗口 DPI 倍率（dpi_scale = dpi / 96）。
#include <windows.h>

#include <string>

namespace dpi {

struct RuntimeAwareness {
    bool attempted = false;
    bool succeeded = false;      // 本次调用确实设置了 awareness（或已处于目标状态）
    bool already_aware = false;  // 调用失败但进程已是 PerMonitor(PerMonitorV2)，通常由清单声明
    unsigned long error = 0;     // SetProcessDpiAwarenessContext 失败时的 GetLastError()
    std::string result;          // set | already-per-monitor | fallback-system-aware | failed | not-attempted
};

// 在创建任何线程/窗口之前调用一次；后续调用返回首次结果。
RuntimeAwareness ensure_per_monitor_v2() noexcept;
// 首次 ensure 的结果（未调用时 result="not-attempted"）。
const RuntimeAwareness& runtime_awareness() noexcept;

// awareness 上下文/线程/窗口的文本名：PER_MONITOR_AWARE_V2 / PER_MONITOR_AWARE / SYSTEM_AWARE /
// UNAWARE_GDISCALED / UNAWARE / UNKNOWN。用 AreDpiAwarenessContextsEqual 区分 V1 与 V2。
std::string context_name(DPI_AWARENESS_CONTEXT context) noexcept;
std::string process_awareness_name() noexcept;
std::string window_awareness_name(HWND hwnd) noexcept;

// 窗口所在显示器的有效 DPI / 96（窗口无效/查询失败回退 1.0）。
float scale_for_window(HWND hwnd) noexcept;

}  // namespace dpi
