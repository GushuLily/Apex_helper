#include "hook.hpp"

#include <mutex>

namespace hook {
namespace {

// 全局钩子状态：WH_KEYBOARD_LL 的 hMod=GetModuleHandleW(nullptr), dwThreadId=0 形式在 exe 内
// 可用，回调在安装线程的消息循环里执行；进程内只需要一个活动钩子。
std::mutex g_hook_mtx;
HHOOK g_hook = nullptr;
KeyboardHook::Sink g_sink;
DWORD g_thread_id = 0;

LRESULT CALLBACK keyboard_proc(int nCode, WPARAM wParam, LPARAM lParam) {
    if (nCode == HC_ACTION && lParam != 0) {
        const auto* info = reinterpret_cast<const KBDLLHOOKSTRUCT*>(lParam);
        // 忽略 SendInput 等软件注入（LLKHF_INJECTED）：输出键回流会被误当物理按键。
        if ((info->flags & LLKHF_INJECTED) == 0) {
            apex::KeyEvent ev;
            if (translate_key_message(wParam, info->vkCode, static_cast<std::uint64_t>(GetTickCount64()), ev)) {
                KeyboardHook::Sink sink;
                HHOOK h = nullptr;
                {
                    std::lock_guard<std::mutex> lk(g_hook_mtx);
                    sink = g_sink;
                    h = g_hook;
                }
                if (sink) {
                    // 回调线程里不让异常越过 C 边界；sink 约定为快速入队。
                    try {
                        sink(ev);
                    } catch (...) {
                    }
                }
                return CallNextHookEx(h, nCode, wParam, lParam);
            }
        }
    }
    return CallNextHookEx(nullptr, nCode, wParam, lParam);
}

}  // namespace

bool translate_key_message(WPARAM wParam, DWORD vk_code, std::uint64_t timestamp_ms, apex::KeyEvent& out) noexcept {
    bool down = false;
    switch (wParam) {
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
            down = true;
            break;
        case WM_KEYUP:
        case WM_SYSKEYUP:
            down = false;
            break;
        default:
            return false;
    }
    if (vk_code == 0 || vk_code > 254) return false;
    out.vk = static_cast<int>(vk_code);
    out.down = down;
    out.timestamp_ms = timestamp_ms;
    return true;
}

KeyboardHook::~KeyboardHook() {
    if (owns_) stop();
}

bool KeyboardHook::start(Sink sink, std::string* err) {
    if (!sink) {
        if (err != nullptr) *err = "KeyboardHook::start: sink 为空";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_hook_mtx);
    if (g_hook != nullptr) {
        if (err != nullptr) *err = "KeyboardHook: 已有活动钩子（进程内仅支持一个实例）";
        return false;
    }
    // 确保当前线程有消息队列：stop() 的 PostThreadMessageW(WM_QUIT) 依赖它。
    MSG probe{};
    PeekMessageW(&probe, nullptr, 0, 0, PM_NOREMOVE);

    g_sink = std::move(sink);
    g_thread_id = GetCurrentThreadId();
    g_hook = SetWindowsHookExW(WH_KEYBOARD_LL, &keyboard_proc, GetModuleHandleW(nullptr), 0);
    if (g_hook == nullptr) {
        const DWORD code = GetLastError();
        g_sink = nullptr;
        g_thread_id = 0;
        if (err != nullptr) {
            *err = "SetWindowsHookExW(WH_KEYBOARD_LL) 失败，GetLastError=" + std::to_string(code);
        }
        return false;
    }
    owns_ = true;
    if (err != nullptr) err->clear();
    return true;
}

void KeyboardHook::stop() {
    DWORD tid = 0;
    {
        std::lock_guard<std::mutex> lk(g_hook_mtx);
        if (g_hook != nullptr) {
            // 仅当本实例是安装者，或调用方显式 stop 时卸载；全局唯一，直接卸载即可。
            UnhookWindowsHookEx(g_hook);
            g_hook = nullptr;
        }
        g_sink = nullptr;
        tid = g_thread_id;
        g_thread_id = 0;
    }
    owns_ = false;
    if (tid != 0) {
        // 唤醒安装线程里阻塞的 GetMessage（run_message_loop）；没有消息循环时无害。
        PostThreadMessageW(tid, WM_QUIT, 0, 0);
    }
}

bool KeyboardHook::active() const noexcept {
    std::lock_guard<std::mutex> lk(g_hook_mtx);
    return g_hook != nullptr;
}

int KeyboardHook::run_message_loop() {
    MSG msg{};
    for (;;) {
        const BOOL r = GetMessageW(&msg, nullptr, 0, 0);
        if (r == 0) return 0;   // WM_QUIT（stop() 投递）
        if (r == -1) return -1; // GetMessage 出错
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

}  // namespace hook
