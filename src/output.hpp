#pragma once
// 输出后端契约（t6）：
//   BackendKind  Kmnet（kmBoxNet 硬件，主）| SendInput（Win32 软件注入，备用；无双机模式）
//   Backend      统一接口；所有方法线程安全，可从不同线程并发调用（内部串行化）。
//
// 语义约定：
//   init(cfg, err)  按 cfg 初始化当前后端。成功返回 true 且 err 为空；失败返回 false 且 err 非空。
//                   SendInput：总是成功。
//                   Kmnet：校验 kmnet_ip / kmnet_port / kmnet_mac 并同步握手（无设备时最多阻塞约 3s）。
//                          首次握手失败也返回 false + err，但后端进入「自动重连」状态：后台线程按
//                          节流间隔重发握手，期间 ready()==false、move_mouse/key 立即返回 false；
//                          重连成功后无需再次 init 即恢复可用。配置本身非法（IP/MAC 格式错误）时不重试。
//   shutdown()      停止后台重连并释放资源（幂等）。之后 move_mouse/key 返回 false，直到再次 init。
//                   尚未抬起的按键会尽力先发送抬起，避免卡键。
//   move_mouse()    注入相对位移 (dx,dy)（屏幕像素，非绝对坐标）；成功返回 true。
//   key(vk,down)    按下/抬起一个虚拟键；vk 为 Win32 VK（1..254）。键盘 VK 之外也支持
//                   鼠标键 VK_LBUTTON/VK_RBUTTON/VK_MBUTTON/VK_XBUTTON1/VK_XBUTTON2。
//   kind()          后端类型。
//   ready()         当前是否可注入（SendInput：init 成功后为 true；Kmnet：链路已连接为 true）。
//   status()        供 UI「状态」页显示的一行中文状态（线程安全）。
#include "config.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace output {

enum class BackendKind { Kmnet, SendInput };

// 后端规范名（与 config.output_backend 的取值一致）："kmnet" / "sendinput"。
constexpr const char* kind_name(BackendKind kind) noexcept {
    return kind == BackendKind::Kmnet ? "kmnet" : "sendinput";
}

// 配置字符串 -> 后端：仅 "sendinput" 选 SendInput，其余（含 "kmnet" 与未知值）选 Kmnet
// （与 config::clamp 对非法值回退默认值 "kmnet" 的语义一致）。
BackendKind kind_from_string(std::string_view name) noexcept;
BackendKind kind_from_config(const config::AppConfig& cfg) noexcept;

// Win32 虚拟键 -> USB HID Keyboard/Keypad usage（kmBox SDK 的 kmNet_keydown/kmNet_keyup 接收 HID usage，
// 不是 Win32 VK：例如 'A' 的 VK 是 0x41，而 HID usage 是 0x04；'P' 的 VK 0x50 在 HID 里是 LeftArrow）。
// 鼠标键（VK_LBUTTON 等）不由本函数处理；无对应 HID usage 时返回 0（调用方按「不支持该键」处理）。
int vk_to_hid_usage(int vk) noexcept;

class Backend {
public:
    virtual ~Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    virtual bool init(const config::AppConfig& cfg, std::string& err) = 0;
    virtual void shutdown() = 0;
    virtual bool move_mouse(int dx, int dy) = 0;
    virtual bool key(int vk, bool down) = 0;
    virtual BackendKind kind() const noexcept = 0;

    virtual bool ready() const noexcept { return false; }
    virtual std::string status() const { return {}; }

protected:
    Backend() = default;
};

// 工厂：按类型创建未初始化的后端（Kmnet / SendInput 各一个实现）。
std::unique_ptr<Backend> make_backend(BackendKind kind);

// 便捷工厂：按 cfg.output_backend 选择后端（等价于 make_backend(kind_from_config(cfg))）。
std::unique_ptr<Backend> make_backend_for_config(const config::AppConfig& cfg);

}  // namespace output
