#pragma once
// 全局键盘低层钩子（WH_KEYBOARD_LL）封装（t5）：捕获物理按键 -> KeyEvent。
//
// 线程与消息泵要求（集成必读）：
//   - SetWindowsHookExW(WH_KEYBOARD_LL, ..., hMod, 0) 的回调由系统投递到「安装钩子的线程」，
//     并且要求该线程运行 Windows 消息循环（GetMessage / PeekMessage + DispatchMessage）。
//     一个只做 sleep/计算、从不泵消息的线程收不到任何钩子回调。
//   - 推荐用法 A（独立钩子线程 + 控制器 run 线程）：
//         hook.start([](const apex::KeyEvent& ev) { controller.push_event(ev); });
//         hook.run_message_loop();      // 在钩子线程里泵消息；stop() 会投递 WM_QUIT 使其返回
//     另一线程调用 controller.run()；关闭时 controller.request_stop(); hook.stop();。
//   - 推荐用法 B（单线程身法线程，不用 controller.run()）：
//         hook.start(sink);             // 在该线程安装
//         while (!quit) { 泵消息(PeekMessage/DispatchMessage); controller.tick(now_ms); }
//   - 回调运行在钩子线程；sink 必须快速返回（StrafeController::push_event 只是加锁入队，满足要求）。
//     回调内不得阻塞等待其它线程，也不得在回调里调用 stop()（会与钩子锁互等）。
//   - 本钩子只捕获、不拦截：始终 CallNextHookEx，物理按键照常到达游戏。
//   - LLKHF_INJECTED 事件（SendInput 注入）被忽略，避免输出键回流形成自激；kmnet 硬件注入以真实
//     HID 身份到达，不会被标记为 injected，其回声由 StrafeController 处理。

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "types.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace hook {

// 把 WH_KEYBOARD_LL 的 wParam + KBDLLHOOKSTRUCT.vkCode 翻译成 KeyEvent（纯函数，可测）：
//   WM_KEYDOWN / WM_SYSKEYDOWN -> down=true；WM_KEYUP / WM_SYSKEYUP -> down=false；
//   其余消息、vk 不在 1..254 -> 返回 false（out 不变）。
// timestamp_ms 由调用方提供（钩子内使用 GetTickCount64()）。
bool translate_key_message(WPARAM wParam, DWORD vk_code, std::uint64_t timestamp_ms, apex::KeyEvent& out) noexcept;

class KeyboardHook {
public:
    using Sink = std::function<void(const apex::KeyEvent&)>;

    KeyboardHook() = default;
    ~KeyboardHook();

    KeyboardHook(const KeyboardHook&) = delete;
    KeyboardHook& operator=(const KeyboardHook&) = delete;

    // 在当前线程安装 WH_KEYBOARD_LL 全局钩子（全进程同一时刻仅支持一个活动实例）。
    // 成功后回调经 sink 投递 KeyEvent；sink 为空返回 false。失败时 *err 非空（若提供）。
    // 必须随后在当前线程泵消息（run_message_loop() 或自己的消息循环），否则收不到回调。
    bool start(Sink sink, std::string* err = nullptr);

    // 卸载钩子、清空 sink，并向安装线程投递 WM_QUIT 以结束 run_message_loop()（幂等，任意线程可调）。
    void stop();

    // 当前是否有已安装的钩子（全局状态）。
    bool active() const noexcept;

    // 在当前（安装钩子的）线程泵消息，直到收到 WM_QUIT（由 stop() 投递）或 GetMessage 出错。
    // 返回退出原因：0 = WM_QUIT 正常退出，-1 = GetMessage 失败。
    int run_message_loop();

private:
    bool owns_ = false;  // 本实例是否成功安装了钩子（析构时仅由拥有者调用 stop）
};

}  // namespace hook
