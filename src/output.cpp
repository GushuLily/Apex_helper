// 输出模块公共部分 + SendInput 后端（Win32 软件注入，备用）。
// SendInput 只做相对鼠标移动与按键按下/抬起；无双机（kmnet 硬件）模式相关逻辑。
#include "output.hpp"

#include <windows.h>

#include <algorithm>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace output {

// Kmnet 后端的构造入口（定义在 output_kmnet.cpp），对公共头保持隐藏。
std::unique_ptr<Backend> make_kmnet_backend();

BackendKind kind_from_string(std::string_view name) noexcept {
    return name == "sendinput" ? BackendKind::SendInput : BackendKind::Kmnet;
}

BackendKind kind_from_config(const config::AppConfig& cfg) noexcept {
    return kind_from_string(cfg.output_backend);
}

namespace {

// 需要 KEYEVENTF_EXTENDEDKEY 的键（否则方向键/导航键会与数字小键盘混淆）。
bool is_extended_vk(int vk) noexcept {
    switch (vk) {
        case VK_PRIOR:
        case VK_NEXT:
        case VK_END:
        case VK_HOME:
        case VK_LEFT:
        case VK_UP:
        case VK_RIGHT:
        case VK_DOWN:
        case VK_INSERT:
        case VK_DELETE:
        case VK_DIVIDE:
        case VK_NUMLOCK:
        case VK_RCONTROL:
        case VK_RMENU:
        case VK_LWIN:
        case VK_RWIN:
        case VK_APPS:
        case VK_SNAPSHOT:
        case VK_CANCEL:
            return true;
        default:
            return false;
    }
}

// 鼠标按键 VK（0x01,0x02,0x04,0x05,0x06）；注意 0x03 是键盘 VK_CANCEL，不在此列。
bool is_mouse_vk(int vk) noexcept {
    return vk == VK_LBUTTON || vk == VK_RBUTTON || vk == VK_MBUTTON || vk == VK_XBUTTON1 ||
           vk == VK_XBUTTON2;
}

// 构造一个「抬起 vk」的 SendInput 输入（键盘或鼠标键）。
bool make_key_up_input(int vk, INPUT& in) noexcept {
    in = INPUT{};
    if (is_mouse_vk(vk)) {
        in.type = INPUT_MOUSE;
        switch (vk) {
            case VK_LBUTTON: in.mi.dwFlags = MOUSEEVENTF_LEFTUP; return true;
            case VK_RBUTTON: in.mi.dwFlags = MOUSEEVENTF_RIGHTUP; return true;
            case VK_MBUTTON: in.mi.dwFlags = MOUSEEVENTF_MIDDLEUP; return true;
            case VK_XBUTTON1:
            case VK_XBUTTON2:
                in.mi.dwFlags = MOUSEEVENTF_XUP;
                in.mi.mouseData = (vk == VK_XBUTTON1) ? XBUTTON1 : XBUTTON2;
                return true;
            default:
                return false;
        }
    }
    in.type = INPUT_KEYBOARD;
    in.ki.wVk = static_cast<WORD>(vk);
    in.ki.wScan = static_cast<WORD>(MapVirtualKeyW(static_cast<UINT>(vk), MAPVK_VK_TO_VSC));
    in.ki.dwFlags = KEYEVENTF_KEYUP | (is_extended_vk(vk) ? KEYEVENTF_EXTENDEDKEY : 0u);
    return true;
}

class SendInputBackend final : public Backend {
public:
    bool init(const config::AppConfig& cfg, std::string& err) override {
        (void)cfg;
        std::lock_guard<std::mutex> lock(mu_);
        if (initialized_) {
            release_all_locked();
        }
        pressed_.clear();
        initialized_ = true;
        last_error_ = 0;
        err.clear();
        return true;
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lock(mu_);
        if (initialized_) {
            release_all_locked();
        }
        pressed_.clear();
        initialized_ = false;
    }

    bool move_mouse(int dx, int dy) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_) {
            return false;
        }
        if (dx == 0 && dy == 0) {
            return true;
        }
        INPUT in{};
        in.type = INPUT_MOUSE;
        in.mi.dx = dx;
        in.mi.dy = dy;
        in.mi.dwFlags = MOUSEEVENTF_MOVE;  // 相对位移（非绝对坐标）
        return send_locked(&in);
    }

    bool key(int vk, bool down) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || vk < 1 || vk > 254) {
            return false;
        }

        INPUT in{};
        if (is_mouse_vk(vk)) {
            in.type = INPUT_MOUSE;
            switch (vk) {
                case VK_LBUTTON: in.mi.dwFlags = down ? MOUSEEVENTF_LEFTDOWN : MOUSEEVENTF_LEFTUP; break;
                case VK_RBUTTON: in.mi.dwFlags = down ? MOUSEEVENTF_RIGHTDOWN : MOUSEEVENTF_RIGHTUP; break;
                case VK_MBUTTON: in.mi.dwFlags = down ? MOUSEEVENTF_MIDDLEDOWN : MOUSEEVENTF_MIDDLEUP; break;
                case VK_XBUTTON1:
                case VK_XBUTTON2:
                    in.mi.dwFlags = down ? MOUSEEVENTF_XDOWN : MOUSEEVENTF_XUP;
                    in.mi.mouseData = (vk == VK_XBUTTON1) ? XBUTTON1 : XBUTTON2;
                    break;
                default:
                    return false;
            }
        } else {
            in.type = INPUT_KEYBOARD;
            in.ki.wVk = static_cast<WORD>(vk);
            in.ki.wScan = static_cast<WORD>(MapVirtualKeyW(static_cast<UINT>(vk), MAPVK_VK_TO_VSC));
            in.ki.dwFlags = (is_extended_vk(vk) ? KEYEVENTF_EXTENDEDKEY : 0u) |
                            (down ? 0u : KEYEVENTF_KEYUP);
        }

        if (!send_locked(&in)) {
            return false;
        }
        if (down) {
            pressed_.insert(vk);
        } else {
            pressed_.erase(vk);
        }
        return true;
    }

    BackendKind kind() const noexcept override { return BackendKind::SendInput; }

    bool ready() const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        return initialized_;
    }

    std::string status() const override {
        std::lock_guard<std::mutex> lock(mu_);
        if (initialized_) {
            return "SendInput：已就绪（软件注入）";
        }
        return last_error_ == 0
                   ? "SendInput：未初始化"
                   : "SendInput：已关闭（上次 SendInput 错误码 " + std::to_string(last_error_) + "）";
    }

private:
    bool send_locked(const INPUT* in) {
        const UINT sent = SendInput(1, const_cast<INPUT*>(in), sizeof(INPUT));
        if (sent != 1) {
            last_error_ = GetLastError();
            return false;
        }
        return true;
    }

    // 按「后按先放」的顺序抬起所有仍处于按下状态的键/鼠标键，避免 shutdown 后卡键。
    void release_all_locked() {
        for (auto it = pressed_.rbegin(); it != pressed_.rend(); ++it) {
            INPUT in{};
            if (make_key_up_input(*it, in)) {
                (void)send_locked(&in);
            }
        }
    }

    mutable std::mutex mu_;
    bool initialized_ = false;
    std::set<int> pressed_;  // 已成功按下的键，shutdown 时统一抬起
    DWORD last_error_ = 0;
};

}  // namespace

std::unique_ptr<Backend> make_backend(BackendKind kind) {
    switch (kind) {
        case BackendKind::Kmnet:
            return make_kmnet_backend();
        case BackendKind::SendInput:
            return std::make_unique<SendInputBackend>();
    }
    return nullptr;
}

std::unique_ptr<Backend> make_backend_for_config(const config::AppConfig& cfg) {
    return make_backend(kind_from_config(cfg));
}

}  // namespace output
