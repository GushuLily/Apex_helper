// apex_helper 入口：加载配置 -> 启动引擎 -> 运行 ImGui 叠加层 -> 停止引擎。
#include "config.hpp"
#include "dpi.hpp"
#include "engine.hpp"
#include "gui.hpp"

#include <windows.h>

#include <string>

namespace {

std::wstring utf8_to_wide(const std::string& text) {
    if (text.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), n);
    return out;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    // DPI 感知：清单已声明 PerMonitorV2；这里在创建任何线程/窗口前再做一次运行时兜底并检查返回值
    // （清单已生效时调用可能返回 ERROR_ACCESS_DENIED，dpi 模块会识别为 already-per-monitor，
    // 不当作失败）。必须在 engine.start()（会启动抓屏/推理线程）之前执行。
    (void)dpi::ensure_per_monitor_v2();

    // 首次运行没有 config.json、或文件损坏：load_app_config 已把 cfg 重置为默认值，直接继续用默认值。
    config::AppConfig cfg;
    std::string load_err;
    (void)config::load_app_config(cfg, load_err);

    engine::Engine engine;
    std::string start_err;
    if (!engine.start(cfg, &start_err)) {
        const std::wstring msg = L"无法启动引擎：\n" + utf8_to_wide(start_err);
        MessageBoxW(nullptr, msg.c_str(), L"Apex Helper", MB_OK | MB_ICONERROR);
        return 1;
    }

    const int rc = gui::run(instance, engine, cfg);
    engine.stop();
    return rc;
}
