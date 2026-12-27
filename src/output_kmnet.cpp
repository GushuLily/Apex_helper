// kmBoxNet 后端：封装官方 SDK（third_party/kmbox/kmboxNet.cpp，ip:port + 连接码）。
//
// 协议事实（读 SDK 源码可得）：
//   * kmNet_init 创建 UDP socket（SOCK_DGRAM）并向 ip:port 发 cmd_connect 握手，等盒子回包；
//   * 每个 kmNet_mouse_move / kmNet_keydown / kmNet_keyup ... 都是 sendto 后阻塞 recvfrom 等回包；
//   * NetRxReturnHandle 把返回值强制清 0，因此「超时/无设备」不能靠 SDK 返回值发现；
//   * SDK 没有 disconnect/shutdown API，socket 句柄是全局变量 sockClientfd，收发缓冲是全局 tx/rx。
// 本封装因此做三件事：
//   1) 每次调用后校验 SDK 全局 tx/rx 回显（cmd 与 indexpts 一致）来判断链路是否真的通；
//   2) 握手成功后把接收超时从 3s 缩短到 kRxTimeoutMs，无设备时单次失败最多阻塞约 250ms；
//   3) 判定断线后关闭 socket、置为断开，由后台线程按 kReconnectIntervalMs 节流重发 kmNet_init
//      自动重连（未连接期间 move_mouse/key 立即返回 false，不阻塞调用方）。
#include "output.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#pragma warning(push)
#pragma warning(disable : 4828)  // 第三方 GBK 头文件注释在 /utf-8 下的非法字符告警（仅屏蔽此处包含）
#include "kmbox/kmboxNet.h"
#pragma warning(pop)

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>

// SDK 内部全局收发缓冲（kmboxNet.cpp 中非 static 定义）：仅用于回显校验。
extern client_tx tx;
extern client_tx rx;

namespace output {

int vk_to_hid_usage(int vk) noexcept {
    // 字母 A..Z -> HID usage 0x04..0x1D（VK 是 0x41..0x5A，两者不同）。
    if (vk >= 'A' && vk <= 'Z') return 0x04 + (vk - 'A');
    // 数字行 1..9 -> 0x1E..0x26，0 -> 0x27。
    if (vk >= '1' && vk <= '9') return 0x1E + (vk - '1');
    if (vk == '0') return 0x27;
    // 小键盘数字：KP_1..KP_9 = 0x59..0x61，KP_0 = 0x62。
    if (vk == VK_NUMPAD0) return 0x62;
    if (vk >= VK_NUMPAD1 && vk <= VK_NUMPAD9) return 0x58 + (vk - VK_NUMPAD0);
    // 功能键：F1..F12 = 0x3A..0x45；F13..F24 = 0x68..0x73。
    if (vk >= VK_F1 && vk <= VK_F12) return 0x3A + (vk - VK_F1);
    if (vk >= VK_F13 && vk <= VK_F24) return 0x68 + (vk - VK_F13);
    switch (vk) {
        case VK_RETURN: return 0x28;
        case VK_ESCAPE: return 0x29;
        case VK_BACK: return 0x2A;
        case VK_TAB: return 0x2B;
        case VK_SPACE: return 0x2C;
        case VK_OEM_MINUS: return 0x2D;   // - _
        case VK_OEM_PLUS: return 0x2E;    // = +
        case VK_OEM_4: return 0x2F;       // [ {
        case VK_OEM_6: return 0x30;       // ] }
        case VK_OEM_5: return 0x31;       // \ |
        case VK_OEM_8: return 0x32;       // 非 US # ~（近似）
        case VK_OEM_1: return 0x33;       // ; :
        case VK_OEM_7: return 0x34;       // ' "
        case VK_OEM_3: return 0x35;       // ` ~
        case VK_OEM_COMMA: return 0x36;   // , <
        case VK_OEM_PERIOD: return 0x37;  // . >
        case VK_OEM_2: return 0x38;       // / ?
        case VK_OEM_102: return 0x64;     // 非 US \ |（ISO 额外键）
        case VK_CAPITAL: return 0x39;
        case VK_SNAPSHOT: return 0x46;
        case VK_SCROLL: return 0x47;
        case VK_PAUSE: return 0x48;
        case VK_INSERT: return 0x49;
        case VK_HOME: return 0x4A;
        case VK_PRIOR: return 0x4B;       // PageUp
        case VK_DELETE: return 0x4C;
        case VK_END: return 0x4D;
        case VK_NEXT: return 0x4E;        // PageDown
        case VK_RIGHT: return 0x4F;
        case VK_LEFT: return 0x50;
        case VK_DOWN: return 0x51;
        case VK_UP: return 0x52;
        case VK_NUMLOCK: return 0x53;
        case VK_DIVIDE: return 0x54;      // KP /
        case VK_MULTIPLY: return 0x55;    // KP *
        case VK_SUBTRACT: return 0x56;    // KP -
        case VK_ADD: return 0x57;         // KP +
        case VK_DECIMAL: return 0x63;     // KP .
        case VK_LCONTROL: return 0xE0;
        case VK_LSHIFT: return 0xE1;
        case VK_LMENU: return 0xE2;
        case VK_LWIN: return 0xE3;
        case VK_RCONTROL: return 0xE4;
        case VK_RSHIFT: return 0xE5;
        case VK_RMENU: return 0xE6;
        case VK_RWIN: return 0xE7;
        case VK_CONTROL: return 0xE0;     // 通用 VK：按左修饰键发送
        case VK_SHIFT: return 0xE1;
        case VK_MENU: return 0xE2;
        case VK_APPS: return 0x65;
        default: return 0;                // 无 HID 映射：调用方视为不支持该键
    }
}

namespace {

constexpr DWORD kRxTimeoutMs = 250;                            // 握手后每次操作的接收超时
constexpr std::chrono::milliseconds kReconnectIntervalMs{1000};  // 自动重连的最小间隔（节流）

// 鼠标键 VK（0x01,0x02,0x04,0x05,0x06）走 kmNet_mouse_* 接口，不参与 VK→HID 转换。
bool is_mouse_key_vk(int vk) noexcept {
    return vk == VK_LBUTTON || vk == VK_RBUTTON || vk == VK_MBUTTON || vk == VK_XBUTTON1 ||
           vk == VK_XBUTTON2;
}

bool valid_ipv4(const std::string& ip) noexcept {
    in_addr addr{};
    return InetPtonA(AF_INET, ip.c_str(), &addr) == 1;
}

bool hex_digit(char ch) noexcept {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

// 连接码/MAC：SDK 的 StrToHex(mac, 4) 固定读取 8 个十六进制字符。
bool valid_mac(const std::string& mac) noexcept {
    if (mac.size() != 8) {
        return false;
    }
    for (const char ch : mac) {
        if (!hex_digit(ch)) {
            return false;
        }
    }
    return true;
}

class KmnetBackend final : public Backend {
public:
    ~KmnetBackend() override { stop_worker(); }

    bool init(const config::AppConfig& cfg, std::string& err) override {
        err.clear();
        stop_worker();

        {
            std::lock_guard<std::mutex> lock(state_mu_);
            const config::AppConfig defaults = config::default_config();
            ip_ = cfg.kmnet_ip.empty() ? defaults.kmnet_ip : cfg.kmnet_ip;
            const int port = (cfg.kmnet_port >= 1 && cfg.kmnet_port <= 65535) ? cfg.kmnet_port
                                                                             : defaults.kmnet_port;
            port_ = std::to_string(port);
            mac_ = cfg.kmnet_mac.empty() ? defaults.kmnet_mac : cfg.kmnet_mac;

            std::string bad;
            if (!valid_ipv4(ip_)) {
                bad = "kmNet 配置无效：kmnet_ip 不是合法的 IPv4 地址（" + ip_ + "）";
            } else if (!valid_mac(mac_)) {
                bad = "kmNet 配置无效：kmnet_mac 必须是 8 位十六进制连接码（" + mac_ + "）";
            }
            last_error_.clear();
            connected_ = false;
            next_retry_ = std::chrono::steady_clock::time_point::max();
            if (!bad.empty()) {
                initialized_ = false;
                last_error_ = bad;
                err = bad;
                return false;
            }
            initialized_ = true;
        }

        // 同步做第一次握手，失败原因通过 err 立即返回；后台线程随后按节流间隔自动重连。
        std::string first_error;
        attempt_connect(&first_error);

        {
            std::lock_guard<std::mutex> lock(state_mu_);
            stop_ = false;
        }
        try {
            worker_ = std::thread(&KmnetBackend::worker_main, this);
        } catch (...) {
            if (first_error.empty()) {
                first_error = "kmNet 无法启动自动重连线程";
            }
        }

        if (!first_error.empty()) {
            err = first_error;
            return false;
        }
        return true;
    }

    void shutdown() override { stop_worker(); }

    bool move_mouse(int dx, int dy) override {
        const short sx = static_cast<short>(std::clamp(dx, -32768, 32767));
        const short sy = static_cast<short>(std::clamp(dy, -32768, 32767));
        if (!connected()) {
            return false;
        }
        std::lock_guard<std::mutex> sdk(sdk_mu_);
        if (!connected_locked()) {
            return false;
        }
        const int rc = kmNet_mouse_move(sx, sy);
        return finish_call_locked(rc, "mouse_move");
    }

    bool key(int vk, bool down) override {
        if (vk < 1 || vk > 254) {
            return false;
        }
        // kmNet_keydown/keyup 接收 USB HID usage；键盘键必须先把 Win32 VK 转成 HID（鼠标键走 mouse API）。
        // 无映射的键直接返回 false，不当作链路失败（不能触发断线重连）。
        if (!is_mouse_key_vk(vk) && vk_to_hid_usage(vk) == 0) {
            return false;
        }
        if (!connected()) {
            return false;
        }
        std::lock_guard<std::mutex> sdk(sdk_mu_);
        if (!connected_locked()) {
            return false;
        }
        const int rc = send_key_locked(vk, down);
        if (!finish_call_locked(rc, down ? "keydown" : "keyup")) {
            return false;
        }
        if (down) {
            pressed_.insert(vk);
        } else {
            pressed_.erase(vk);
        }
        return true;
    }

    BackendKind kind() const noexcept override { return BackendKind::Kmnet; }

    bool ready() const noexcept override { return connected(); }

    std::string status() const override {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (!initialized_) {
            return last_error_.empty() ? "kmNet：未初始化" : "kmNet：初始化失败 — " + last_error_;
        }
        if (connected_) {
            return "kmNet：已连接 " + ip_ + ":" + port_;
        }
        if (!last_error_.empty()) {
            return "kmNet：" + ip_ + ":" + port_ + " 未连接（自动重连中）— " + last_error_;
        }
        return "kmNet：" + ip_ + ":" + port_ + " 未连接（自动重连中）";
    }

private:
    bool connected() const noexcept {
        std::lock_guard<std::mutex> lock(state_mu_);
        return connected_;
    }

    // 调用方必须持有 sdk_mu_。connected_ 只在持有 sdk_mu_ 时被改写（或后台线程已 join）。
    bool connected_locked() const noexcept { return connected_; }

    // 调用方必须持有 sdk_mu_：关闭 SDK socket 并释放本次 init 取得的 WSA 引用。
    void close_socket_locked() noexcept {
        if (sockClientfd != 0 && sockClientfd != INVALID_SOCKET) {
            closesocket(sockClientfd);
        }
        sockClientfd = 0;
        if (wsa_pending_) {
            WSACleanup();
            wsa_pending_ = false;
        }
    }

    // 调用方必须持有 sdk_mu_：SDK 是否回显了本次请求（cmd 与 indexpts 一致）。
    static bool reply_echoed_locked() noexcept {
        return rx.head.cmd == tx.head.cmd && rx.head.indexpts == tx.head.indexpts;
    }

    // 调用方必须持有 sdk_mu_：把按键请求分派到 SDK 键盘或鼠标键 API。
    // 注意 SDK 的键盘接口参数是 USB HID usage（见 HidTable.h：KEY_A=0x04, KEY_J=0x0D, KEY_O=0x12…），
    // 不是 Win32 VK；最初直接把 VK 传进去，导致硬件发出错误键码（'P'=0x50 → HID LeftArrow），
    // 游戏读不到 O/P/J/K/L，表现为「按键有应答但 WASD 不生效」。
    static int send_key_locked(int vk, bool down) {
        switch (vk) {
            case VK_LBUTTON: return kmNet_mouse_left(down ? 1 : 0);
            case VK_RBUTTON: return kmNet_mouse_right(down ? 1 : 0);
            case VK_MBUTTON: return kmNet_mouse_middle(down ? 1 : 0);
            case VK_XBUTTON1: return kmNet_mouse_side1(down ? 1 : 0);
            case VK_XBUTTON2: return kmNet_mouse_side2(down ? 1 : 0);
            default: {
                const int usage = vk_to_hid_usage(vk);
                if (usage == 0) return -1;
                return down ? kmNet_keydown(usage) : kmNet_keyup(usage);
            }
        }
    }

    // 调用方必须持有 sdk_mu_：把仍记录为按下的键全部抬起（忽略回包），随后清空记录。
    void release_all_locked() {
        for (const int vk : pressed_) {
            if (!is_mouse_key_vk(vk) && vk_to_hid_usage(vk) == 0) continue;
            (void)send_key_locked(vk, false);
        }
        pressed_.clear();
    }

    // 调用方必须持有 sdk_mu_：根据 SDK 返回值 + 回显判断成功与否；失败则断开并交给后台重连。
    bool finish_call_locked(int rc, const char* what) {
        if (rc != success) {
            link_failed_locked(std::string("kmNet ") + what + " 失败，错误码 " + std::to_string(rc));
            return false;
        }
        if (!reply_echoed_locked()) {
            link_failed_locked(std::string("kmNet ") + what + " 无应答，链路断开");
            return false;
        }
        return true;
    }

    // 调用方必须持有 sdk_mu_：标记链路断开、关闭 socket、通知后台线程重连。
    void link_failed_locked(const std::string& reason) {
        close_socket_locked();
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            connected_ = false;
            last_error_ = reason;
            next_retry_ = std::chrono::steady_clock::now() + kReconnectIntervalMs;
        }
        cv_.notify_all();
    }

    // 同步握手一次（后台线程与 init 共用；sdk_mu_ 串行化所有 SDK 调用）。
    // 成功：connected_=true、清空错误、err_out 为空；失败：设置 next_retry_ 与 last_error_。
    void attempt_connect(std::string* err_out) {
        if (err_out != nullptr) {
            err_out->clear();
        }
        std::lock_guard<std::mutex> sdk(sdk_mu_);

        std::string ip;
        std::string port;
        std::string mac;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            ip = ip_;
            port = port_;
            mac = mac_;
        }

        // SDK 的 API 只接受 char*，缓冲区在栈上、调用期间有效。
        char ip_buf[32] = {};
        char port_buf[16] = {};
        char mac_buf[16] = {};
        std::snprintf(ip_buf, sizeof(ip_buf), "%s", ip.c_str());
        std::snprintf(port_buf, sizeof(port_buf), "%s", port.c_str());
        std::snprintf(mac_buf, sizeof(mac_buf), "%s", mac.c_str());

        std::memset(&rx, 0, sizeof(rx));
        wsa_pending_ = true;  // kmNet_init 内部会调用一次 WSAStartup
        const auto started = std::chrono::steady_clock::now();
        const int rc = kmNet_init(ip_buf, port_buf, mac_buf);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - started)
                                    .count();

        std::string error;
        if (rc != success) {
            error = "kmNet_init 失败，错误码 " + std::to_string(rc) + "（" + ip + ":" + port + "）";
        } else if (rx.head.cmd != cmd_connect || rx.head.indexpts != 0) {
            error = "kmNet 连接失败：" + ip + ":" + port + " 无应答（握手 " +
                    std::to_string(elapsed_ms) + " ms）";
        } else {
            const DWORD timeout = kRxTimeoutMs;
            if (setsockopt(sockClientfd, SOL_SOCKET, SO_RCVTIMEO,
                           reinterpret_cast<const char*>(&timeout), sizeof(timeout)) != 0) {
                error = "kmNet 设置接收超时失败，错误码 " + std::to_string(WSAGetLastError());
            }
        }

        if (!error.empty()) {
            close_socket_locked();
            {
                std::lock_guard<std::mutex> lock(state_mu_);
                connected_ = false;
                last_error_ = error;
                next_retry_ = std::chrono::steady_clock::now() + kReconnectIntervalMs;
            }
            if (err_out != nullptr) {
                *err_out = error;
            }
            return;
        }

        // 重连成功：把上一次连接中遗留的按下键抬起，避免盒子/游戏内卡键。
        release_all_locked();
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            connected_ = true;
            last_error_.clear();
            next_retry_ = std::chrono::steady_clock::time_point::max();
        }
    }

    // 后台重连线程：仅在「已初始化且未连接」时按 next_retry_ 节流重发握手；连接正常时睡眠。
    void worker_main() {
        std::unique_lock<std::mutex> lock(state_mu_);
        for (;;) {
            if (stop_) {
                return;
            }
            if (connected_) {
                cv_.wait(lock, [this] { return stop_ || !connected_; });
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now < next_retry_) {
                cv_.wait_until(lock, next_retry_, [this] { return stop_ || connected_; });
                continue;
            }
            lock.unlock();
            attempt_connect(nullptr);
            lock.lock();
        }
    }

    // 停止后台线程、尽量抬起按下的键、关闭 socket（幂等）。
    void stop_worker() {
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        {
            std::lock_guard<std::mutex> sdk(sdk_mu_);
            if (connected_) {
                release_all_locked();
            }
            pressed_.clear();
            close_socket_locked();
            connected_ = false;
        }
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            initialized_ = false;
            stop_ = false;
            connected_ = false;
            last_error_.clear();
        }
    }

    // ---- 锁顺序：sdk_mu_ -> state_mu_（禁止反向） ----
    mutable std::mutex sdk_mu_;    // 串行化所有 SDK 调用与 socket/tx/rx/pressed_ 访问
    mutable std::mutex state_mu_;  // 保护下面的连接状态与配置字符串
    std::condition_variable cv_;
    std::thread worker_;

    std::string ip_;
    std::string port_;
    std::string mac_;
    std::string last_error_;
    bool connected_ = false;
    bool initialized_ = false;
    bool stop_ = false;
    std::chrono::steady_clock::time_point next_retry_ = std::chrono::steady_clock::time_point::max();

    // 仅 sdk_mu_ 保护：
    std::set<int> pressed_;  // 已成功按下、尚未抬起的键
    bool wsa_pending_ = false;
};

}  // namespace

std::unique_ptr<Backend> make_kmnet_backend() { return std::make_unique<KmnetBackend>(); }

}  // namespace output
