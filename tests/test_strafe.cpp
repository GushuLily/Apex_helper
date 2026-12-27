// 身法模块测试：cfg 解析（真实 autoexec.cfg 夹具）/ 物理 WASD/Space 内置方向 → cfg 键输出 /
// Lurch + Turbo Jump 按住 Space 的脉冲状态机（无 SOCD）/ 差分输出序列 / 禁用与失败重试 / run() 后台循环 /
// hook（KeyEvent 翻译 + WH_KEYBOARD_LL 安装卸载冒烟）。
// 注意：doctest 的 main 由 tests/test_config.cpp 提供，本文件不要再定义 DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN。
#include <doctest.h>

#include "hook.hpp"
#include "output.hpp"
#include "strafe.hpp"
#include "types.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

using Dir = apex::Direction;

// 根目录 autoexec.cfg 的真实内容（夹具）：unbind 一段 + j/k/l/o/p + 四组斜向组合 + 滚轮。
constexpr const char* kRealAutoexec = R"AUTOEXEC(unbind "w"
unbind "s"
unbind "a"
unbind "d"
unbind "space"
unbind "k"
unbind "l"
unbind "o"
unbind "p"
unbind "u"
unbind "y"
unbind "i"
unbind "h"
bind "j" "+jump"
bind "k" "+moveleft"
bind "l" "+moveright"
bind "o" "+forward"
bind "p" "+backward"
bind "u" "+forward;+moveright;"
bind "y" "+forward;+moveleft;"
bind "i" "+backward;+moveleft;"
bind "h" "+backward;+moveright;"
bind "MWHEELUP" "+forward;+jump;"
bind "MWHEELDOWN" "+jump;+jump;"
)AUTOEXEC";

std::set<apex::Direction> Dirs(std::initializer_list<apex::Direction> list) {
    return std::set<apex::Direction>(list);
}

std::set<int> Keys(std::initializer_list<int> list) {
    return std::set<int>(list);
}

apex::KeyEvent E(int vk, bool down, std::uint64_t ts) {
    apex::KeyEvent ev;
    ev.vk = vk;
    ev.down = down;
    ev.timestamp_ms = ts;
    return ev;
}

struct KeyCall {
    int vk = 0;
    bool down = false;
};

// 记录所有 key(vk, down) 调用的假后端（线程安全，供 run() 测试用）。
class RecordingBackend : public output::Backend {
public:
    bool init(const config::AppConfig&, std::string&) override { return true; }
    void shutdown() override {}
    bool move_mouse(int, int) override { return true; }
    bool key(int vk, bool down) override {
        std::lock_guard<std::mutex> lk(mtx_);
        calls_.push_back(KeyCall{vk, down});
        return fail_.count(vk) == 0;
    }
    output::BackendKind kind() const noexcept override { return output::BackendKind::SendInput; }

    void fail_key(int vk) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_.insert(vk);
    }
    void clear_fail() {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_.clear();
    }
    std::vector<KeyCall> calls() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return calls_;
    }
    void clear_calls() {
        std::lock_guard<std::mutex> lk(mtx_);
        calls_.clear();
    }
    bool saw(int vk, bool down) const {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const KeyCall& c : calls_) {
            if (c.vk == vk && c.down == down) return true;
        }
        return false;
    }

private:
    mutable std::mutex mtx_;
    std::vector<KeyCall> calls_;
    std::set<int> fail_;
};

// 调用序列的可读文本，例如 "Y+ Y- U+"。
std::string CallText(const std::vector<KeyCall>& calls) {
    std::string out;
    for (const KeyCall& c : calls) {
        if (!out.empty()) out.push_back(' ');
        out += strafe::vk_name(c.vk);
        out.push_back(c.down ? '+' : '-');
    }
    return out;
}

}  // namespace

TEST_CASE("strafe: 真实 autoexec.cfg 夹具解析出 8 向键位") {
    const apex::KeyMap map = strafe::parse_autoexec(kRealAutoexec);
    auto dirs = [&map](int vk) -> std::set<apex::Direction> {
        const std::set<apex::Direction>* d = map.dirs_for(vk);
        return d != nullptr ? *d : std::set<apex::Direction>{};
    };

    // 8 向 + JUMP 逐键断言。
    CHECK(dirs('J') == Dirs({Dir::JUMP}));
    CHECK(dirs('K') == Dirs({Dir::L}));
    CHECK(dirs('L') == Dirs({Dir::R}));
    CHECK(dirs('O') == Dirs({Dir::F}));
    CHECK(dirs('P') == Dirs({Dir::B}));
    CHECK(dirs('U') == Dirs({Dir::F, Dir::R}));
    CHECK(dirs('Y') == Dirs({Dir::F, Dir::L}));
    CHECK(dirs('I') == Dirs({Dir::B, Dir::L}));
    CHECK(dirs('H') == Dirs({Dir::B, Dir::R}));

    // unbind 段：w/s/a/d/space 被解绑后没有重新 bind；k/l/o/p/u/y/i/h 均被重新 bind。
    const int unbound_keys[] = {'W', 'S', 'A', 'D', static_cast<int>(VK_SPACE)};
    for (const int vk : unbound_keys) {
        CHECK(map.dirs_for(vk) == nullptr);
    }
    // 滚轮绑定保留在 vk_to_dirs（伪 VK，不占用 VK_BACK 等真实 VK）。
    CHECK(dirs(strafe::kVkMWheelUp) == Dirs({Dir::F, Dir::JUMP}));
    CHECK(dirs(strafe::kVkMWheelDown) == Dirs({Dir::JUMP}));
    CHECK(strafe::kVkMWheelUp != VK_BACK);
    CHECK(strafe::kVkMWheelDown != VK_BACK);
    CHECK(map.vk_to_dirs.size() == 11);

    // 反向表 dirs_to_vk：键位输出 = cfg 同组 VK；滚轮不可注入，不进入反向表。
    CHECK(map.dirs_to_vk.size() == 9);
    CHECK(map.key_for(Dirs({Dir::JUMP})) == 'J');
    CHECK(map.key_for(Dirs({Dir::L})) == 'K');
    CHECK(map.key_for(Dirs({Dir::R})) == 'L');
    CHECK(map.key_for(Dirs({Dir::F})) == 'O');
    CHECK(map.key_for(Dirs({Dir::B})) == 'P');
    CHECK(map.key_for(Dirs({Dir::F, Dir::R})) == 'U');
    CHECK(map.key_for(Dirs({Dir::F, Dir::L})) == 'Y');
    CHECK(map.key_for(Dirs({Dir::B, Dir::L})) == 'I');
    CHECK(map.key_for(Dirs({Dir::B, Dir::R})) == 'H');
    CHECK(map.key_for(Dirs({Dir::F, Dir::JUMP})) == 0);
    CHECK_FALSE(strafe::is_injectable_vk(strafe::kVkMWheelUp));
    CHECK_FALSE(strafe::is_injectable_vk(strafe::kVkMWheelDown));
    CHECK(strafe::is_injectable_vk('J'));

    // 键名辅助函数。
    CHECK(strafe::vk_name('J') == "J");
    CHECK(strafe::vk_name('O') == "O");
    CHECK(strafe::vk_name(VK_SPACE) == "SPACE");
    CHECK(strafe::vk_name(strafe::kVkMWheelUp) == "MWHEELUP");
    CHECK(strafe::vk_name(strafe::kVkMWheelDown) == "MWHEELDOWN");
    CHECK(strafe::key_name_to_vk("space") == VK_SPACE);
    CHECK(strafe::key_name_to_vk("MWHEELUP") == strafe::kVkMWheelUp);
    CHECK(strafe::key_name_to_vk("MWHEELDOWN") == strafe::kVkMWheelDown);
    CHECK(strafe::key_name_to_vk("j") == 'J');
    CHECK(strafe::key_name_to_vk("nope") == 0);
}

TEST_CASE("strafe: cfg 解析子集（unbind / 重绑 / 注释 / 未识别动作 / 引号外分号）") {
    const char* text =
        "\xEF\xBB\xBF"  // UTF-8 BOM
        "// 整行注释\r\n"
        "unbind \"w\"\n"
        "bind \"w\" \"+forward\"\n"
        "unbind \"w\" // 行尾注释\n"
        "bind \"q\" \"+forward;+bogus;\"\n"
        "bind \"x\" \"+forward\"\n"
        "bind \"x\" \"+attack\"\n"  // 未识别动作 -> 视为解绑
        "BIND \"Z\" \"+MOVELEFT;+JUMP;\"\n"
        "bind \"1\" \"+backward\"\n"
        "unbindall\n"  // 不在子集内：忽略
        "bind \"r\" \"+moveright\" ; bind \"t\" \"+backward\"\n"  // 引号外的 ';' 分隔两条语句
        "bind \"space\" \"+jump\"\n"
        "unbind space\n";

    const apex::KeyMap map = strafe::parse_autoexec(text);
    auto dirs = [&map](int vk) -> std::set<apex::Direction> {
        const std::set<apex::Direction>* d = map.dirs_for(vk);
        return d != nullptr ? *d : std::set<apex::Direction>{};
    };
    CHECK(map.dirs_for('W') == nullptr);
    CHECK(dirs('Q') == Dirs({Dir::F}));
    CHECK(map.dirs_for('X') == nullptr);
    CHECK(dirs('Z') == Dirs({Dir::L, Dir::JUMP}));
    CHECK(dirs('1') == Dirs({Dir::B}));
    CHECK(dirs('R') == Dirs({Dir::R}));
    CHECK(dirs('T') == Dirs({Dir::B}));
    CHECK(map.dirs_for(VK_SPACE) == nullptr);  // unbind space 生效
    CHECK(map.vk_to_dirs.size() == 5);         // Q Z 1 R T

    // 重新 bind 覆盖旧绑定；未知键名整条忽略。
    const apex::KeyMap rebind = strafe::parse_autoexec("bind \"k\" \"+moveleft\"\nbind \"k\" \"+backward\"\nbind \"nokey\" \"+forward\"\n");
    CHECK(rebind.dirs_for('K') != nullptr);
    CHECK(*rebind.dirs_for('K') == Dirs({Dir::B}));
    CHECK(rebind.key_for(Dirs({Dir::B})) == 'K');
    CHECK(rebind.key_for(Dirs({Dir::L})) == 0);
    CHECK_FALSE(rebind.empty());
    CHECK(strafe::parse_autoexec("").empty());
}

TEST_CASE("strafe: load_autoexec 读文件成功 / 缺文件报错") {
    static std::atomic<unsigned> seq{0};
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("apex_strafe_test_" + std::to_string(seq.fetch_add(1)) + ".cfg");
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        REQUIRE(f.good());
        f << kRealAutoexec;
        f.flush();
        REQUIRE(f.good());
    }
    std::string err = "stale";
    const apex::KeyMap map = strafe::load_autoexec(path.string(), err);
    CHECK(err.empty());
    CHECK_FALSE(map.empty());
    CHECK(map.key_for(Dirs({Dir::F, Dir::R})) == 'U');
    CHECK(map.key_for(Dirs({Dir::JUMP})) == 'J');
    std::error_code ec;
    std::filesystem::remove(path, ec);

    const std::filesystem::path missing =
        std::filesystem::temp_directory_path() /
        ("apex_strafe_test_missing_" + std::to_string(seq.fetch_add(1)) + ".cfg");
    err.clear();
    const apex::KeyMap none = strafe::load_autoexec(missing.string(), err);
    CHECK(none.empty());
    CHECK_FALSE(err.empty());
}

TEST_CASE("strafe: desired_keys 同组 VK / 贪心覆盖 / 滚轮不可注入") {
    const apex::KeyMap map = strafe::parse_autoexec(kRealAutoexec);
    CHECK(strafe::desired_keys(map, {}).empty());
    CHECK(strafe::desired_keys(map, Dirs({Dir::F})) == Keys({'O'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::B})) == Keys({'P'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::L})) == Keys({'K'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::R})) == Keys({'L'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::F, Dir::L})) == Keys({'Y'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::F, Dir::R})) == Keys({'U'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::B, Dir::L})) == Keys({'I'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::B, Dir::R})) == Keys({'H'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::F, Dir::B, Dir::L})) == Keys({'I', 'O'}));
    CHECK(strafe::desired_keys(map, Dirs({Dir::F, Dir::L, Dir::R})) == Keys({'U', 'K'}));
    // {F,JUMP} 只在 MWHEELUP 上有同组绑定（不可注入）-> 拆成 j + o。
    CHECK(strafe::desired_keys(map, Dirs({Dir::F, Dir::JUMP})) == Keys({'J', 'O'}));
    // {F,R,JUMP}：贪心先取组大小 2 的 {F,R}->'U'，再取 JUMP->'J'。
    CHECK(strafe::desired_keys(map, Dirs({Dir::F, Dir::R, Dir::JUMP})) == Keys({'J', 'U'}));
}
TEST_CASE("strafe: 物理 WASD/Space 内置方向 → cfg 输出键（不依赖物理键 bind）") {
    const apex::KeyMap map = strafe::parse_autoexec(kRealAutoexec);
    REQUIRE(map.dirs_for('W') == nullptr);  // cfg 里 w 已 unbind，方向必须来自内置映射

    RecordingBackend be;
    strafe::StrafeController c(map, &be);

    c.push_event(E('W', true, 10));
    CHECK(c.tick(10));
    CHECK(c.snapshot().directions == Dirs({Dir::F}));
    CHECK(CallText(be.calls()) == "O+");
    c.push_event(E('W', false, 20));
    CHECK(c.tick(20));
    CHECK(c.snapshot().directions.empty());

    c.push_event(E('S', true, 30));
    CHECK(c.tick(30));
    CHECK(c.snapshot().directions == Dirs({Dir::B}));
    c.push_event(E('S', false, 40));
    CHECK(c.tick(40));

    c.push_event(E('A', true, 50));
    CHECK(c.tick(50));
    CHECK(c.snapshot().directions == Dirs({Dir::L}));
    c.push_event(E('A', false, 60));
    CHECK(c.tick(60));

    c.push_event(E('D', true, 70));
    CHECK(c.tick(70));
    CHECK(c.snapshot().directions == Dirs({Dir::R}));
    c.push_event(E('D', false, 80));
    CHECK(c.tick(80));

    // 物理 W+D 同时按住 -> {F,R} -> cfg 同组键 u；松开后全抬。
    c.push_event(E('W', true, 90));
    c.push_event(E('D', true, 100));
    CHECK(c.tick(100));
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::R}));
    CHECK(c.snapshot().injected_keys == Keys({'U'}));
    c.push_event(E('W', false, 110));
    c.push_event(E('D', false, 120));
    CHECK(c.tick(120));
    CHECK(c.snapshot().directions.empty());

    // Space -> JUMP -> cfg 的 j；轻点（<30ms）只产生 J+ / J-，不触发移动脉冲。
    c.push_event(E(VK_SPACE, true, 130));
    CHECK(c.tick(130));
    CHECK(c.snapshot().directions == Dirs({Dir::JUMP}));
    CHECK(c.snapshot().lurch_active);
    CHECK(c.snapshot().lurch_phase_down);
    c.push_event(E(VK_SPACE, false, 150));
    CHECK(c.tick(150));
    CHECK(c.snapshot().directions.empty());
    CHECK_FALSE(c.snapshot().lurch_active);

    CHECK(CallText(be.calls()) == "O+ O- P+ P- K+ K- L+ L- U+ U- J+ J-");
}

TEST_CASE("strafe: WASD 组合 → cfg 对角键；Space 与之并集并保持 JUMP") {
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);

    c.push_event(E('W', true, 10));
    CHECK(c.tick(10));  // O+
    c.push_event(E('A', true, 20));
    CHECK(c.tick(20));  // O- Y+
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L}));

    c.push_event(E(VK_SPACE, true, 30));
    CHECK(c.tick(30));  // J+；Y 保持
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L, Dir::JUMP}));
    CHECK(c.snapshot().lurch_active);
    CHECK(c.snapshot().lurch_phase_down);
    CHECK(c.snapshot().injected_keys == Keys({'Y', 'J'}));

    c.push_event(E(VK_SPACE, false, 35));
    CHECK(c.tick(35));  // J-；W+A 仍按住 -> Y 保持
    CHECK_FALSE(c.snapshot().lurch_active);
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L}));
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));

    c.push_event(E('W', false, 40));
    CHECK(c.tick(40));  // F+L -> {L}：Y- K+
    CHECK(c.snapshot().directions == Dirs({Dir::L}));
    c.push_event(E('A', false, 50));
    CHECK(c.tick(50));  // K-
    CHECK(c.snapshot().directions.empty());
    CHECK(CallText(be.calls()) == "O+ O- Y+ J+ J- Y- K+ K-");
}

TEST_CASE("strafe: Lurch 按住 Space 持续脉冲移动键（hold 状态机，非只认边沿）") {
    strafe::StrafeOptions opts;
    opts.lurch_down_ms = 30;
    opts.lurch_up_ms = 20;
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be, opts);

    c.push_event(E('W', true, 100));
    CHECK(c.tick(100));  // O+
    c.push_event(E(VK_SPACE, true, 110));
    CHECK(c.tick(110));  // J+；O 保持（按下相位）
    CHECK(c.snapshot().lurch_active);
    CHECK(c.snapshot().lurch_phase_down);
    CHECK(c.snapshot().injected_keys == Keys({'O', 'J'}));

    CHECK_FALSE(c.tick(130));  // 未到 30ms：状态不变
    CHECK(c.snapshot().lurch_phase_down);

    CHECK(c.tick(140));  // 按住满 30ms -> 抬起相位：O-，J 保持
    CHECK_FALSE(c.snapshot().lurch_phase_down);
    CHECK(c.snapshot().injected_keys == Keys({'J'}));

    CHECK_FALSE(c.tick(159));  // 未到 20ms
    CHECK(c.tick(160));        // 20ms 到 -> 再按下：O+
    CHECK(c.snapshot().lurch_phase_down);
    CHECK(c.snapshot().injected_keys == Keys({'O', 'J'}));

    CHECK(c.tick(190));  // 再抬起：O-
    CHECK_FALSE(c.snapshot().lurch_phase_down);

    c.push_event(E(VK_SPACE, false, 200));
    CHECK(c.tick(200));  // 松开 Space：J-，移动键恢复常按 O+
    CHECK_FALSE(c.snapshot().lurch_active);
    CHECK(c.snapshot().directions == Dirs({Dir::F}));
    CHECK(c.snapshot().injected_keys == Keys({'O'}));

    c.push_event(E('W', false, 210));
    CHECK(c.tick(210));  // O-
    CHECK(CallText(be.calls()) == "O+ J+ O- O+ O- J- O+ O-");

    // Turbo Jump（legacy 默认节奏）：只按住 Space 也会连发 J——
    // 先按住 150ms 启动延迟 + 13ms 首个下压（即 163ms 前保持 J），随后 11ms 抬起 / 13ms 按下循环。
    RecordingBackend be3;
    strafe::StrafeController c3(strafe::parse_autoexec(kRealAutoexec), &be3);
    c3.push_event(E(VK_SPACE, true, 0));
    CHECK(c3.tick(0));  // J+；进入启动延迟（150ms + 13ms 后首次抬起）
    CHECK(c3.snapshot().turbo_jump_active);
    CHECK(c3.snapshot().turbo_jump_phase_down);
    CHECK(c3.snapshot().injected_keys == Keys({'J'}));
    CHECK_FALSE(c3.tick(30));   // 无移动键：Lurch 相位切换不产生输出
    CHECK_FALSE(c3.tick(60));
    CHECK_FALSE(c3.tick(120));
    CHECK(c3.snapshot().turbo_jump_phase_down);
    CHECK_FALSE(c3.tick(162));  // 仍未到 163ms：J 一直保持按下
    CHECK(c3.snapshot().turbo_jump_phase_down);
    CHECK(c3.tick(163));        // 163ms -> 第一次抬起 J（11ms 抬起相位）
    CHECK_FALSE(c3.snapshot().turbo_jump_phase_down);
    CHECK(c3.snapshot().injected_keys.empty());
    CHECK(c3.tick(174));        // +11ms -> 再按下 J（13ms 按下相位）
    CHECK(c3.snapshot().turbo_jump_phase_down);
    CHECK(c3.tick(187));        // +13ms -> 抬起 J
    CHECK_FALSE(c3.snapshot().turbo_jump_phase_down);
    CHECK(c3.tick(198));        // +11ms -> 再按下 J
    CHECK(c3.snapshot().turbo_jump_phase_down);
    c3.push_event(E(VK_SPACE, false, 205));
    CHECK(c3.tick(205));        // 松开 Space -> J-、退出连发
    CHECK_FALSE(c3.snapshot().turbo_jump_active);
    CHECK(c3.snapshot().injected_keys.empty());
    CHECK(CallText(be3.calls()) == "J+ J- J+ J- J+ J-");
}

TEST_CASE("strafe: Lurch 无移动方向仅保持 JUMP；关闭 Lurch 不脉冲") {
    strafe::StrafeOptions opts;
    opts.lurch_down_ms = 30;
    opts.lurch_up_ms = 20;
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be, opts);

    // 只按 Space：持续按住跨过多个脉冲相位，也只有 J+（没有移动键可脉冲，J 一直保持）。
    c.push_event(E(VK_SPACE, true, 10));
    CHECK(c.tick(10));  // J+
    CHECK(c.snapshot().lurch_active);
    CHECK_FALSE(c.tick(45));  // 转到抬起相位；无移动键可抬，J 保持
    CHECK_FALSE(c.snapshot().lurch_phase_down);
    CHECK(c.snapshot().injected_keys == Keys({'J'}));
    CHECK(c.snapshot().directions == Dirs({Dir::JUMP}));

    // 抬起相位期间按 W：不立刻输出 O；到按下相位才输出。
    c.push_event(E('W', true, 55));
    CHECK_FALSE(c.tick(55));
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::JUMP}));
    CHECK(c.tick(65));  // 按下相位（65..95）-> O+
    CHECK(c.snapshot().lurch_phase_down);
    CHECK(c.tick(95));  // 抬起 -> O-，J 保持
    c.push_event(E(VK_SPACE, false, 100));
    CHECK(c.tick(100));  // J- 后 O+（W 仍按住）
    CHECK(c.snapshot().injected_keys == Keys({'O'}));
    c.push_event(E('W', false, 110));
    CHECK(c.tick(110));  // O-
    CHECK(CallText(be.calls()) == "J+ O+ O- J- O+ O-");

    // 关闭 Lurch：Space 仍是 JUMP（J 保持），但移动键不再脉冲。
    strafe::StrafeOptions no_lurch;
    no_lurch.lurch_enabled = false;
    no_lurch.lurch_down_ms = 30;
    no_lurch.lurch_up_ms = 20;
    RecordingBackend be2;
    strafe::StrafeController c2(strafe::parse_autoexec(kRealAutoexec), &be2, no_lurch);
    c2.push_event(E('W', true, 10));
    CHECK(c2.tick(10));  // O+
    c2.push_event(E(VK_SPACE, true, 15));
    CHECK(c2.tick(15));  // J+
    CHECK_FALSE(c2.tick(100));  // 时间过去多个周期也不切换
    CHECK_FALSE(c2.snapshot().lurch_active);
    CHECK(c2.snapshot().injected_keys == Keys({'O', 'J'}));
    CHECK(CallText(be2.calls()) == "O+ J+");

    // 关闭 Turbo Jump：Space 按住只保持 J 长按，超过启动延迟也不连发。
    strafe::StrafeOptions no_turbo;
    no_turbo.turbo_jump_enabled = false;
    RecordingBackend be3;
    strafe::StrafeController c3(strafe::parse_autoexec(kRealAutoexec), &be3, no_turbo);
    c3.push_event(E(VK_SPACE, true, 10));
    CHECK(c3.tick(10));  // J+
    CHECK_FALSE(c3.tick(300));  // 已超过 150ms 启动延迟，但关闭连发 -> 不切换
    CHECK_FALSE(c3.snapshot().turbo_jump_active);
    CHECK(c3.snapshot().injected_keys == Keys({'J'}));
    CHECK(CallText(be3.calls()) == "J+");
}

TEST_CASE("strafe: 差分输出序列（无 SOCD 并集 / 先抬后按 / 物理键不重复发）") {
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);

    // 1) 物理 A(L) -> 输出 K。
    c.push_event(E('A', true, 10));
    CHECK(c.tick(10));
    CHECK(CallText(be.calls()) == "K+");

    // 2) 再按物理 D(R)：无 SOCD，dirs = {L,R}；无同组键 -> 贪心拆成 K + L（K 已注入、补按 L）。
    c.push_event(E('D', true, 20));
    CHECK(c.tick(20));
    CHECK(c.snapshot().directions == Dirs({Dir::L, Dir::R}));
    CHECK(CallText(be.calls()) == "K+ L+");

    // 3) 松开 A -> 只剩 R -> 输出 L，抬 K。
    c.push_event(E('A', false, 30));
    CHECK(c.tick(30));
    CHECK(c.snapshot().directions == Dirs({Dir::R}));
    CHECK(CallText(be.calls()) == "K+ L+ K-");

    // 4) 松开 D -> 空。
    c.push_event(E('D', false, 40));
    CHECK(c.tick(40));
    CHECK(c.snapshot().directions.empty());
    CHECK(CallText(be.calls()) == "K+ L+ K- L-");

    // 5) 物理 O（cfg 绑定 F）正被按住：输出键 O 已由物理键直达，不重复注入。
    c.push_event(E('O', true, 50));
    CHECK_FALSE(c.tick(50));
    CHECK(c.snapshot().directions == Dirs({Dir::F}));
    CHECK(CallText(be.calls()) == "K+ L+ K- L-");

    // 6) 物理 W 也按 F：仍只由物理 O 提供前进，不注入。
    c.push_event(E('W', true, 60));
    CHECK_FALSE(c.tick(60));
    CHECK(c.snapshot().directions == Dirs({Dir::F}));

    // 7) 物理 K（cfg 绑定 L）按下 -> dirs {F,L} -> 同组键 Y 未被物理按住 -> 注入 Y。
    c.push_event(E('K', true, 70));
    CHECK(c.tick(70));
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L}));
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));
    CHECK(CallText(be.calls()) == "K+ L+ K- L- Y+");

    // 8) 松开 O、再松开 W：F 由 W 仍支撑；K 物理按住，输出键 K 不需要注入。
    c.push_event(E('O', false, 80));
    CHECK_FALSE(c.tick(80));
    c.push_event(E('W', false, 90));
    CHECK(c.tick(90));  // dirs {L} -> 输出 K 物理按住 -> 只抬 Y
    CHECK(c.snapshot().directions == Dirs({Dir::L}));
    CHECK(c.snapshot().injected_keys.empty());
    CHECK(CallText(be.calls()) == "K+ L+ K- L- Y+ Y-");

    c.push_event(E('K', false, 100));
    CHECK_FALSE(c.tick(100));
    CHECK(c.snapshot().directions.empty());
}

TEST_CASE("strafe: 注入键被物理按下时让位（不重复发）并释放注入副本") {
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);

    // 物理 O（F）+ 自动重复；输出键 O 物理按住 -> 不注入。
    c.push_event(E('O', true, 10));
    c.push_event(E('O', true, 11));
    CHECK_FALSE(c.tick(11));
    CHECK(c.snapshot().directions == Dirs({Dir::F}));
    CHECK(be.calls().empty());

    // 物理 A 补 L -> {F,L} -> 注入 Y。
    c.push_event(E('A', true, 20));
    CHECK(c.tick(20));
    CHECK(CallText(be.calls()) == "Y+");
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));

    // 物理按下输出键 Y：游戏已直接收到 Y，抬掉注入副本（让位）。
    c.push_event(E('Y', true, 30));
    CHECK(c.tick(30));
    CHECK(CallText(be.calls()) == "Y+ Y-");
    CHECK(c.snapshot().injected_keys.empty());
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L}));

    // 松开物理 Y：仍需要 Y -> 重新注入。
    c.push_event(E('Y', false, 40));
    CHECK(c.tick(40));
    CHECK(CallText(be.calls()) == "Y+ Y- Y+");
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));

    // 松开 A：只剩 F，由物理 O 按住 -> 抬 Y。
    c.push_event(E('A', false, 50));
    CHECK(c.tick(50));
    CHECK(CallText(be.calls()) == "Y+ Y- Y+ Y-");
    CHECK(c.snapshot().injected_keys.empty());

    c.push_event(E('O', false, 60));
    CHECK_FALSE(c.tick(60));
    CHECK(c.snapshot().directions.empty());
}

TEST_CASE("strafe: set_enabled(false) 立即抬键、禁用期间不输出、重新启用按当前物理状态恢复") {
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);

    c.push_event(E('A', true, 10));
    CHECK(c.tick(10));  // K+
    CHECK(CallText(be.calls()) == "K+");

    // 禁用：下一次 tick 抬起已注入键、方向清空；lurch 状态复位。
    c.set_enabled(false);
    CHECK_FALSE(c.enabled());
    CHECK(c.tick(20));  // 本次 tick 抬起了已注入的 K
    CHECK(c.snapshot().directions.empty());
    CHECK(c.snapshot().injected_keys.empty());
    CHECK_FALSE(c.snapshot().enabled);
    CHECK_FALSE(c.snapshot().lurch_active);
    CHECK(CallText(be.calls()) == "K+ K-");

    // 禁用期间仍跟踪物理按键（W 已按下），但不产生输出。
    c.push_event(E('W', true, 30));
    CHECK_FALSE(c.tick(30));
    CHECK(c.snapshot().directions.empty());
    CHECK(CallText(be.calls()) == "K+ K-");

    // 重新启用：A+W -> {F,L} -> 注入 Y。
    c.set_enabled(true);
    CHECK(c.tick(40));
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L}));
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));
    CHECK(CallText(be.calls()) == "K+ K- Y+");

    // 按住 Space 触发 Lurch（当拍按下相位）；禁用时 J、Y 一并按 VK 升序抬起（J- 先于 Y-）。
    c.push_event(E(VK_SPACE, true, 50));
    CHECK(c.tick(50));
    CHECK(c.snapshot().lurch_active);
    CHECK(CallText(be.calls()) == "K+ K- Y+ J+");
    c.set_enabled(false);
    CHECK(c.tick(60));
    CHECK_FALSE(c.snapshot().lurch_active);
    CHECK(c.snapshot().injected_keys.empty());
    CHECK(CallText(be.calls()) == "K+ K- Y+ J+ J- Y-");
}

TEST_CASE("strafe: 后端失败不记账并自动重试（按下与抬起）") {
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);

    be.fail_key('Y');
    c.push_event(E('W', true, 10));
    c.push_event(E('A', true, 20));
    CHECK_FALSE(c.tick(20));  // {F,L} -> Y 发送失败 -> tick 返回 false、不记账
    CHECK(CallText(be.calls()) == "Y+");
    CHECK(c.snapshot().injected_keys.empty());

    // 后端恢复：下一 tick 重试按下并成功记账。
    be.clear_fail();
    CHECK(c.tick(25));
    CHECK(CallText(be.calls()) == "Y+ Y+");
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));

    // 抬起失败：保持记账，下一 tick 重试抬起。
    be.fail_key('Y');
    c.push_event(E('W', false, 30));
    c.push_event(E('A', false, 40));
    CHECK_FALSE(c.tick(40));
    CHECK(CallText(be.calls()) == "Y+ Y+ Y-");
    CHECK(c.snapshot().injected_keys == Keys({'Y'}));
    CHECK(c.snapshot().directions.empty());

    be.clear_fail();
    CHECK(c.tick(50));
    CHECK(CallText(be.calls()) == "Y+ Y+ Y- Y-");
    CHECK(c.snapshot().injected_keys.empty());
}

TEST_CASE("strafe: set_keymap 替换映射后下一次 tick 按新映射差分（物理方向不变）") {
    const apex::KeyMap custom = strafe::parse_autoexec(
        "bind \"q\" \"+forward\"\nbind \"e\" \"+moveleft\"\nbind \"r\" \"+forward;+moveleft\"\n");
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);

    c.push_event(E('W', true, 10));
    CHECK(c.tick(10));  // O+
    c.push_event(E('A', true, 20));
    CHECK(c.tick(20));  // F+L -> Y+（先抬 O）
    CHECK(CallText(be.calls()) == "O+ O- Y+");

    // 新映射 q->F, e->L, r->F+L：物理 W+A 方向仍是 {F,L}，输出改为 R。
    c.set_keymap(custom);
    CHECK(c.keymap().vk_to_dirs.size() == 3);
    CHECK(c.tick(30));
    CHECK(c.snapshot().directions == Dirs({Dir::F, Dir::L}));
    CHECK(c.snapshot().injected_keys == Keys({'R'}));
    CHECK(CallText(be.calls()) == "O+ O- Y+ Y- R+");

    c.push_event(E('A', false, 40));
    CHECK(c.tick(40));  // 只剩 F -> Q
    CHECK(c.snapshot().directions == Dirs({Dir::F}));
    CHECK(CallText(be.calls()) == "O+ O- Y+ Y- R+ R- Q+");

    c.push_event(E('W', false, 50));
    CHECK(c.tick(50));  // 空 -> Q-
    CHECK(CallText(be.calls()) == "O+ O- Y+ Y- R+ R- Q+ Q-");
}

TEST_CASE("strafe: run()/request_stop() 后台循环发送差分并在退出时抬起全部注入键") {
    RecordingBackend be;
    strafe::StrafeController c(strafe::parse_autoexec(kRealAutoexec), &be);
    std::thread worker([&c]() { c.run(); });

    c.push_event(E('W', true, 10));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!be.saw('O', true) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(be.saw('O', true));
    CHECK(c.snapshot().injected_keys == Keys({'O'}));

    c.request_stop();
    worker.join();
    CHECK(c.stop_requested());
    CHECK(be.saw('O', false));
    CHECK(CallText(be.calls()) == "O+ O-");
    CHECK(c.snapshot().injected_keys.empty());
    CHECK(c.snapshot().directions.empty());
}

TEST_CASE("hook: translate_key_message 映射按下/抬起/系统键/时间戳") {
    apex::KeyEvent ev;
    REQUIRE(hook::translate_key_message(WM_KEYDOWN, 'W', 123, ev));
    CHECK(ev.vk == 'W');
    CHECK(ev.down);
    CHECK(ev.timestamp_ms == 123);

    REQUIRE(hook::translate_key_message(WM_SYSKEYDOWN, VK_MENU, 124, ev));
    CHECK(ev.vk == VK_MENU);
    CHECK(ev.down);
    CHECK(ev.timestamp_ms == 124);

    REQUIRE(hook::translate_key_message(WM_KEYUP, 'W', 125, ev));
    CHECK(ev.vk == 'W');
    CHECK_FALSE(ev.down);
    CHECK(ev.timestamp_ms == 125);

    REQUIRE(hook::translate_key_message(WM_SYSKEYUP, VK_MENU, 126, ev));
    CHECK(ev.vk == VK_MENU);
    CHECK_FALSE(ev.down);
    CHECK(ev.timestamp_ms == 126);

    apex::KeyEvent untouched{7, true, 99};
    CHECK_FALSE(hook::translate_key_message(WM_MOUSEMOVE, 'W', 1, untouched));
    CHECK_FALSE(hook::translate_key_message(WM_KEYDOWN, 0, 1, untouched));
    CHECK_FALSE(hook::translate_key_message(WM_KEYUP, 255, 1, untouched));
    CHECK(untouched.vk == 7);
    CHECK(untouched.down);
    CHECK(untouched.timestamp_ms == 99);
}

TEST_CASE("hook: WH_KEYBOARD_LL 线程内安装 + 消息泵 + stop() 投递 WM_QUIT 退出") {
    hook::KeyboardHook h;
    std::atomic<int> state{0};  // 0 = 未返回, 1 = 已安装并泵消息, -1 = 安装失败

    std::thread pump([&h, &state]() {
        const bool ok = h.start([](const apex::KeyEvent&) {}, nullptr);
        state.store(ok ? 1 : -1, std::memory_order_release);
        if (ok) {
            h.run_message_loop();
        }
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (state.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const int st = state.load(std::memory_order_acquire);
    if (st == 1) {
        CHECK(h.active());
        h.stop();
        CHECK_FALSE(h.active());
        h.stop();  // 幂等
    }
    pump.join();
    REQUIRE(st == 1);
    CHECK_FALSE(h.active());
}
