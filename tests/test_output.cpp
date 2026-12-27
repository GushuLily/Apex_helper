// t6 输出模块测试：工厂 / 配置往返 / Kmnet 配置校验与无设备失败 / SendInput 冒烟。
// 注意：doctest 的 main 由 tests/test_config.cpp 提供，本文件不要再定义 DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN。
#include <doctest.h>

#include "config.hpp"
#include "output.hpp"

#include <windows.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

// 每个用例使用独立的临时 JSON，析构时清理。
struct TempJson {
    std::filesystem::path path;

    explicit TempJson(const char* tag) {
        static std::atomic<unsigned> seq{0};
        const std::string name = std::string("apex_output_test_") + tag + "_" +
                                 std::to_string(seq.fetch_add(1)) + ".json";
        path = std::filesystem::temp_directory_path() / name;
    }
    ~TempJson() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    TempJson(const TempJson&) = delete;
    TempJson& operator=(const TempJson&) = delete;

    std::string str() const { return path.string(); }

    void write(const std::string& text) const {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        REQUIRE(f.good());
        f << text;
        f.flush();
        REQUIRE(f.good());
    }
};

constexpr int kF24 = 0x87;  // 未分配的 VK_F24：冒烟注入不会干扰前台程序

}  // namespace

TEST_CASE("output: 工厂按类型创建后端（Kmnet / SendInput）") {
    auto km = output::make_backend(output::BackendKind::Kmnet);
    REQUIRE(km != nullptr);
    CHECK(km->kind() == output::BackendKind::Kmnet);
    CHECK_FALSE(km->ready());
    CHECK(km->status().find("未初始化") != std::string::npos);
    // 未初始化：动作干净失败，不抛异常。
    CHECK_FALSE(km->move_mouse(1, 0));
    CHECK_FALSE(km->key(0x57, true));
    km->shutdown();  // 幂等
    km->shutdown();

    auto si = output::make_backend(output::BackendKind::SendInput);
    REQUIRE(si != nullptr);
    CHECK(si->kind() == output::BackendKind::SendInput);
    CHECK_FALSE(si->ready());
    CHECK(km.get() != si.get());
    CHECK(km->status().find("kmNet") != std::string::npos);
    CHECK(si->status().find("SendInput") != std::string::npos);
    CHECK_FALSE(si->move_mouse(1, 0));
    CHECK_FALSE(si->key(kF24, true));
    si->shutdown();

    // kmNet_keydown/keyup 需要 USB HID usage，不是 Win32 VK：
    // 回归：过去把 'P'(VK 0x50) 直接传给 SDK → 硬件发出 HID LeftArrow(0x50)，游戏读不到 O/P/J/K/L。
    CHECK(output::vk_to_hid_usage('A') == 0x04);
    CHECK(output::vk_to_hid_usage('H') == 0x0B);
    CHECK(output::vk_to_hid_usage('I') == 0x0C);
    CHECK(output::vk_to_hid_usage('J') == 0x0D);
    CHECK(output::vk_to_hid_usage('K') == 0x0E);
    CHECK(output::vk_to_hid_usage('L') == 0x0F);
    CHECK(output::vk_to_hid_usage('O') == 0x12);
    CHECK(output::vk_to_hid_usage('P') == 0x13);
    CHECK(output::vk_to_hid_usage('U') == 0x18);
    CHECK(output::vk_to_hid_usage('Y') == 0x1C);
    CHECK(output::vk_to_hid_usage('Z') == 0x1D);
    CHECK(output::vk_to_hid_usage('P') != 'P');  // 0x13 != VK 0x50
    CHECK(output::vk_to_hid_usage('1') == 0x1E);
    CHECK(output::vk_to_hid_usage('9') == 0x26);
    CHECK(output::vk_to_hid_usage('0') == 0x27);
    CHECK(output::vk_to_hid_usage(VK_SPACE) == 0x2C);
    CHECK(output::vk_to_hid_usage(VK_RETURN) == 0x28);
    CHECK(output::vk_to_hid_usage(VK_ESCAPE) == 0x29);
    CHECK(output::vk_to_hid_usage(VK_F1) == 0x3A);
    CHECK(output::vk_to_hid_usage(VK_F12) == 0x45);
    CHECK(output::vk_to_hid_usage(VK_F24) == 0x73);
    CHECK(output::vk_to_hid_usage(VK_LEFT) == 0x50);
    CHECK(output::vk_to_hid_usage(VK_UP) == 0x52);
    CHECK(output::vk_to_hid_usage(VK_NUMPAD0) == 0x62);
    CHECK(output::vk_to_hid_usage(VK_NUMPAD1) == 0x59);
    CHECK(output::vk_to_hid_usage(VK_LCONTROL) == 0xE0);
    CHECK(output::vk_to_hid_usage(VK_LSHIFT) == 0xE1);
    CHECK(output::vk_to_hid_usage(VK_LMENU) == 0xE2);
    CHECK(output::vk_to_hid_usage(VK_RSHIFT) == 0xE5);
    CHECK(output::vk_to_hid_usage(VK_SHIFT) == 0xE1);   // 通用 VK 按左修饰键
    CHECK(output::vk_to_hid_usage(VK_LBUTTON) == 0);    // 鼠标键不走 HID 键盘表
    CHECK(output::vk_to_hid_usage(0) == 0);
    CHECK(output::vk_to_hid_usage(0xFF) == 0);
}

TEST_CASE("output: 配置字符串 -> 后端映射") {
    CHECK(output::kind_from_string("kmnet") == output::BackendKind::Kmnet);
    CHECK(output::kind_from_string("sendinput") == output::BackendKind::SendInput);
    // 与 config::clamp 一致：空串/未知值回退默认后端 kmnet。
    CHECK(output::kind_from_string("") == output::BackendKind::Kmnet);
    CHECK(output::kind_from_string("hybrid") == output::BackendKind::Kmnet);
    CHECK(std::string(output::kind_name(output::BackendKind::Kmnet)) == "kmnet");
    CHECK(std::string(output::kind_name(output::BackendKind::SendInput)) == "sendinput");

    const config::AppConfig defaults = config::default_config();
    CHECK(output::kind_from_config(defaults) == output::BackendKind::Kmnet);
    CHECK(output::make_backend_for_config(defaults)->kind() == output::BackendKind::Kmnet);

    config::AppConfig backup = defaults;
    backup.output_backend = "sendinput";
    CHECK(output::kind_from_config(backup) == output::BackendKind::SendInput);
    auto made = output::make_backend_for_config(backup);
    REQUIRE(made != nullptr);
    CHECK(made->kind() == output::BackendKind::SendInput);
}

TEST_CASE("output: 输出配置 JSON 往返") {
    TempJson tmp("roundtrip");
    const config::AppConfig defaults = config::default_config();

    config::AppConfig saved = defaults;
    saved.output_backend = "sendinput";
    saved.kmnet_ip = "10.0.0.7";
    saved.kmnet_port = 5678;
    saved.kmnet_mac = "A1B2C3D4";

    std::string err = "stale";
    REQUIRE(config::save_config(tmp.str(), saved, err));
    CHECK(err.empty());

    config::AppConfig loaded;
    err = "stale";
    REQUIRE(config::load_config(tmp.str(), loaded, err));
    CHECK(err.empty());
    CHECK(loaded.output_backend == "sendinput");
    CHECK(loaded.kmnet_ip == "10.0.0.7");
    CHECK(loaded.kmnet_port == 5678);
    CHECK(loaded.kmnet_mac == "A1B2C3D4");
    CHECK(output::kind_from_config(loaded) == output::BackendKind::SendInput);
    CHECK(output::make_backend_for_config(loaded)->kind() == output::BackendKind::SendInput);

    // 第二次往返：换回 kmnet，其余字段保持。
    saved.output_backend = "kmnet";
    saved.kmnet_port = 1;
    REQUIRE(config::save_config(tmp.str(), saved, err));
    REQUIRE(config::load_config(tmp.str(), loaded, err));
    CHECK(loaded.output_backend == "kmnet");
    CHECK(loaded.kmnet_port == 1);
    CHECK(output::kind_from_config(loaded) == output::BackendKind::Kmnet);

    // 非法 output_backend：load 后按 clamp 回退默认 "kmnet"。
    tmp.write(R"({"output_backend":"bogus","kmnet_port":70000})");
    REQUIRE(config::load_config(tmp.str(), loaded, err));
    CHECK(loaded.output_backend == defaults.output_backend);
    CHECK(loaded.kmnet_port == 65535);
    CHECK(loaded.kmnet_ip == defaults.kmnet_ip);
    CHECK(output::kind_from_config(loaded) == output::BackendKind::Kmnet);
}

TEST_CASE("output: Kmnet 非法配置 init 失败并带错误（快速返回、不启动重连）") {
    auto km = output::make_backend(output::BackendKind::Kmnet);
    REQUIRE(km != nullptr);

    config::AppConfig cfg = config::default_config();
    cfg.kmnet_ip = "not-an-ip";
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_FALSE(km->init(cfg, err));
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    CHECK(elapsed_ms < 1000);  // 纯配置校验，不触网
    CHECK_FALSE(err.empty());
    CHECK(err.find("kmnet_ip") != std::string::npos);
    CHECK_FALSE(km->ready());
    CHECK(km->status().find("初始化失败") != std::string::npos);
    CHECK_FALSE(km->move_mouse(5, 5));
    CHECK_FALSE(km->key(0x57, true));

    // MAC 连接码必须是 8 位十六进制。
    config::AppConfig bad_mac = config::default_config();
    bad_mac.kmnet_mac = "XYZ";
    err.clear();
    CHECK_FALSE(km->init(bad_mac, err));
    CHECK_FALSE(err.empty());
    CHECK(err.find("kmnet_mac") != std::string::npos);
    CHECK_FALSE(km->ready());
    km->shutdown();
}

TEST_CASE("output: Kmnet 无设备时 init 失败带错误、可安全关闭") {
    auto km = output::make_backend(output::BackendKind::Kmnet);
    REQUIRE(km != nullptr);

    config::AppConfig cfg = config::default_config();
    cfg.kmnet_ip = "127.0.0.1";
    cfg.kmnet_port = 1;             // 本机未监听的 UDP 端口：不会真的有盒子应答
    cfg.kmnet_mac = "00000000";

    std::string err = "stale";
    CHECK_FALSE(km->init(cfg, err));
    CHECK_FALSE(err.empty());
    CHECK(err.find("127.0.0.1:1") != std::string::npos);
    CHECK_FALSE(km->ready());
    CHECK(km->status().find("未连接") != std::string::npos);

    // 断开状态下动作立即失败，不阻塞调用线程。
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_FALSE(km->move_mouse(10, 0));
    CHECK_FALSE(km->key(0x57, true));
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    CHECK(elapsed_ms < 100);

    // 关闭需在有限时间内完成（即使后台线程正在做一次重连握手）。
    km->shutdown();
    CHECK_FALSE(km->ready());
    CHECK_FALSE(km->move_mouse(10, 0));
    CHECK_FALSE(km->key(0x57, true));
    km->shutdown();  // 幂等
}

TEST_CASE("output: SendInput 冒烟（初始化 / 移动 / 按键 / 关闭 / 重复初始化）") {
    auto si = output::make_backend(output::BackendKind::SendInput);
    REQUIRE(si != nullptr);

    const config::AppConfig cfg = config::default_config();
    std::string err = "stale";
    REQUIRE(si->init(cfg, err));
    CHECK(err.empty());
    CHECK(si->ready());
    CHECK(si->kind() == output::BackendKind::SendInput);
    CHECK(si->status().find("已就绪") != std::string::npos);

    CHECK(si->move_mouse(0, 0));
    CHECK(si->move_mouse(2, 2));
    CHECK(si->move_mouse(-2, -2));

    CHECK(si->key(kF24, true));
    CHECK(si->key(kF24, false));
    CHECK(si->key(kF24, false));  // 重复抬起无害

    CHECK_FALSE(si->key(0, true));    // 非法 VK
    CHECK_FALSE(si->key(255, true));  // 超出 1..254

    // 重复 init（应清理状态并继续可用）。
    err = "stale";
    CHECK(si->init(cfg, err));
    CHECK(err.empty());
    CHECK(si->ready());

    si->shutdown();
    CHECK_FALSE(si->ready());
    CHECK_FALSE(si->move_mouse(1, 1));
    CHECK_FALSE(si->key(kF24, true));
    si->shutdown();  // 幂等

    // shutdown 后可再次 init。
    err = "stale";
    CHECK(si->init(cfg, err));
    CHECK(err.empty());
    CHECK(si->ready());
    CHECK(si->move_mouse(1, 0));
    CHECK(si->move_mouse(-1, 0));
    si->shutdown();
    CHECK_FALSE(si->ready());
}
