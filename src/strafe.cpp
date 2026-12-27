#include "strafe.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>
#include <vector>

namespace strafe {
namespace {

std::string_view trim_view(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::string to_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else out.push_back(c);
    }
    return out;
}

std::string to_upper(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (c >= 'a' && c <= 'z') out.push_back(static_cast<char>(c - 'a' + 'A'));
        else out.push_back(c);
    }
    return out;
}

// cfg 键名表（全小写）；单字符字母/数字在 key_name_to_vk 里直接处理。
struct NamedKey {
    const char* name;
    int vk;
};

const NamedKey kNamedKeys[] = {
    {"space", VK_SPACE},        {"spacebar", VK_SPACE},
    {"enter", VK_RETURN},       {"return", VK_RETURN},
    {"tab", VK_TAB},            {"escape", VK_ESCAPE},
    {"esc", VK_ESCAPE},         {"backspace", VK_BACK},
    {"shift", VK_SHIFT},        {"ctrl", VK_CONTROL},
    {"control", VK_CONTROL},    {"alt", VK_MENU},
    {"capslock", VK_CAPITAL},   {"up", VK_UP},
    {"down", VK_DOWN},          {"left", VK_LEFT},
    {"right", VK_RIGHT},        {"insert", VK_INSERT},
    {"delete", VK_DELETE},      {"home", VK_HOME},
    {"end", VK_END},            {"pageup", VK_PRIOR},
    {"pgup", VK_PRIOR},         {"pagedown", VK_NEXT},
    {"pgdn", VK_NEXT},          {"pause", VK_PAUSE},
    {"scrolllock", VK_SCROLL},  {"numlock", VK_NUMLOCK},
    {"printscreen", VK_SNAPSHOT},
    // 鼠标键：VK 合法但 WH_KEYBOARD_LL 不会投递（键盘钩子只收键盘事件）。
    {"mouse1", VK_LBUTTON},     {"mouse2", VK_RBUTTON},
    {"mouse3", VK_MBUTTON},     {"mouse4", VK_XBUTTON1},
    {"mouse5", VK_XBUTTON2},    {"lbutton", VK_LBUTTON},
    {"rbutton", VK_RBUTTON},    {"mbutton", VK_MBUTTON},
    {"xbutton1", VK_XBUTTON1},  {"xbutton2", VK_XBUTTON2},
    // 滚轮：使用本模块的伪 VK，不占用 VK_BACK(0x08) 等真实 VK。
    {"mwheelup", kVkMWheelUp},  {"wheelup", kVkMWheelUp},
    {"mwheeldown", kVkMWheelDown}, {"wheeldown", kVkMWheelDown},
    {"f1", VK_F1},  {"f2", VK_F2},   {"f3", VK_F3},   {"f4", VK_F4},
    {"f5", VK_F5},  {"f6", VK_F6},   {"f7", VK_F7},   {"f8", VK_F8},
    {"f9", VK_F9},  {"f10", VK_F10}, {"f11", VK_F11}, {"f12", VK_F12},
    {"semicolon", VK_OEM_1},    {"equals", VK_OEM_PLUS},
    {"comma", VK_OEM_COMMA},    {"minus", VK_OEM_MINUS},
    {"period", VK_OEM_PERIOD},  {"slash", VK_OEM_2},
    {"backtick", VK_OEM_3},     {"grave", VK_OEM_3},
    {"lbracket", VK_OEM_4},     {"backslash", VK_OEM_5},
    {"rbracket", VK_OEM_6},     {"quote", VK_OEM_7},
};

// 单个动作词 -> Direction；未识别返回 Direction::Count。
apex::Direction action_to_direction(std::string_view token) {
    std::string word = to_lower(trim_view(token));
    if (!word.empty() && word.front() == '+') word.erase(word.begin());
    // 去掉首尾残留空白（"+ forward" 这类写法）。
    const std::string_view w = trim_view(word);
    if (w == "forward") return apex::Direction::F;
    if (w == "backward") return apex::Direction::B;
    if (w == "moveleft") return apex::Direction::L;
    if (w == "moveright") return apex::Direction::R;
    if (w == "jump") return apex::Direction::JUMP;
    return apex::Direction::Count;
}

// 把 cfg 文本切成语句，每条语句是一组 token（引号内空白/分号保留在同一 token）。
std::vector<std::vector<std::string>> tokenize_statements(std::string_view text) {
    std::vector<std::vector<std::string>> stmts;
    std::vector<std::string> cur;
    std::string tok;
    bool has_tok = false;
    bool in_quote = false;
    char quote_char = 0;

    auto flush_tok = [&]() {
        if (has_tok) {
            cur.push_back(tok);
            tok.clear();
            has_tok = false;
        }
    };
    auto flush_stmt = [&]() {
        flush_tok();
        if (!cur.empty()) {
            stmts.push_back(std::move(cur));
            cur.clear();
        }
    };

    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n) {
        const char c = text[i];
        if (in_quote) {
            if (c == '\\' && i + 1 < n && (text[i + 1] == '"' || text[i + 1] == '\'' || text[i + 1] == '\\')) {
                tok.push_back(text[i + 1]);
                i += 2;
                continue;
            }
            if (c == quote_char) {
                in_quote = false;
            } else {
                tok.push_back(c);
            }
            ++i;
            continue;
        }
        if (c == '"' || c == '\'') {
            in_quote = true;
            quote_char = c;
            has_tok = true;
            ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && text[i + 1] == '/') {
            while (i < n && text[i] != '\n') ++i;
            continue;
        }
        if (c == '\r') {
            ++i;
            continue;
        }
        if (c == '\n' || c == ';') {
            flush_stmt();
            ++i;
            continue;
        }
        if (c == ' ' || c == '\t') {
            flush_tok();
            ++i;
            continue;
        }
        tok.push_back(c);
        has_tok = true;
        ++i;
    }
    flush_stmt();
    return stmts;
}

// 物理按键的内置方向映射：W/A/S/D -> 移动轴，Space -> JUMP。
// 仓库 autoexec.cfg 会 unbind 这些物理键并用 j/k/l/o/p/u/y/i/h 接替移动/跳跃；
// 因此方向输入不能只查 cfg 绑定表（查表会得到空集，导致按 WASD/Space 完全不动）。
void add_intrinsic_directions(int vk, std::set<apex::Direction>& out) {
    switch (vk) {
        case 'W': out.insert(apex::Direction::F); break;
        case 'S': out.insert(apex::Direction::B); break;
        case 'A': out.insert(apex::Direction::L); break;
        case 'D': out.insert(apex::Direction::R); break;
        case VK_SPACE: out.insert(apex::Direction::JUMP); break;
        default: break;
    }
}

// 物理按住集合 -> 生效方向集合（无 SOCD：所有方向直接取并集）。
//   - W/A/S/D/Space 使用内置方向映射；
//   - 其它物理键若在 autoexec.cfg 中 bind 过，则并入其方向组（例如物理按 j 也提供 JUMP）。
std::set<apex::Direction> compute_directions(const apex::KeyMap& map, const std::set<int>& held) {
    std::set<apex::Direction> out;
    for (const int vk : held) {
        add_intrinsic_directions(vk, out);
        if (const std::set<apex::Direction>* ds = map.dirs_for(vk)) {
            out.insert(ds->begin(), ds->end());
        }
    }
    return out;
}

std::uint64_t steady_now_ms() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// ---- 身法发射日志（可选；StrafeOptions::log_path 为空时不写文件） ----
std::string log_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const long long now_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_s(&tm, &tt);
    char date[32];
    std::strftime(date, sizeof(date), "%Y-%m-%d %H:%M:%S", &tm);
    const int ms = static_cast<int>((now_ms % 1000 + 1000) % 1000);
    char out[56];
    std::snprintf(out, sizeof(out), "%s.%03d", date, ms);
    return std::string(out);
}

void emit_log_line(std::FILE* f, const std::string& text) {
    if (f == nullptr) return;
    std::fprintf(f, "%s | %s\n", log_timestamp().c_str(), text.c_str());
    std::fflush(f);
}

std::FILE* open_emit_log(const std::string& path) {
    if (path.empty()) return nullptr;
    const std::filesystem::path p(std::u8string(path.begin(), path.end()));
    std::FILE* f = _wfopen(p.c_str(), L"wb");
    if (f == nullptr) return nullptr;
    std::fputs("# apex_helper strafe emit log v1 | local time with ms | "
               "input=physical key accepted, transition/lurch/jumpauto=state change, emit=backend key call\n",
               f);
    std::fputs("# emit line: <time> | emit <KEY> down=<0/1> ok=<0/1> | trans=<0/1> move=<...> "
               "| lurch=<0/1> phase=<off/down/up> | jumpauto=<0/1> jphase=<off/down/up> | dirs=<...> sent=<...>\n",
               f);
    std::fflush(f);
    return f;
}

std::string dirs_text(const std::set<apex::Direction>& dirs) {
    if (dirs.empty()) return "-";
    std::string out;
    for (const apex::Direction d : dirs) {
        if (!out.empty()) out.push_back(',');
        out += apex::direction_name(d);
    }
    return out;
}

std::string keys_text(const std::set<int>& keys) {
    if (keys.empty()) return "-";
    std::string out;
    for (const int vk : keys) {
        if (!out.empty()) out.push_back(',');
        out += vk_name(vk);
    }
    return out;
}

}  // namespace

int key_name_to_vk(std::string_view name) noexcept {
    try {
        std::string s = to_lower(trim_view(name));
        if (s.empty()) return 0;
        if (s.size() == 1) {
            const char c = s[0];
            if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a' + 'A');
            if (c >= '0' && c <= '9') return static_cast<int>(c);
            if (c == ';') return VK_OEM_1;
            if (c == '=') return VK_OEM_PLUS;
            if (c == ',') return VK_OEM_COMMA;
            if (c == '-') return VK_OEM_MINUS;
            if (c == '.') return VK_OEM_PERIOD;
            if (c == '/') return VK_OEM_2;
            if (c == '`') return VK_OEM_3;
            if (c == '[') return VK_OEM_4;
            if (c == '\\') return VK_OEM_5;
            if (c == ']') return VK_OEM_6;
            if (c == '\'') return VK_OEM_7;
            return 0;
        }
        for (const NamedKey& e : kNamedKeys) {
            if (s == e.name) return e.vk;
        }
        // 数字键小键盘：kp0..kp9 / numpad0..numpad9。
        if (s.rfind("kp", 0) == 0 && s.size() == 3 && s[2] >= '0' && s[2] <= '9') {
            return VK_NUMPAD0 + (s[2] - '0');
        }
        if (s.rfind("numpad", 0) == 0 && s.size() == 7 && s[6] >= '0' && s[6] <= '9') {
            return VK_NUMPAD0 + (s[6] - '0');
        }
        return 0;
    } catch (...) {
        return 0;
    }
}

std::string vk_name(int vk) {
    if (vk >= 'A' && vk <= 'Z') return std::string(1, static_cast<char>(vk));
    if (vk >= '0' && vk <= '9') return std::string(1, static_cast<char>(vk));
    if (vk == kVkMWheelUp) return "MWHEELUP";
    if (vk == kVkMWheelDown) return "MWHEELDOWN";
    for (const NamedKey& e : kNamedKeys) {
        if (e.vk == vk) return to_upper(e.name);
    }
    if (vk >= VK_NUMPAD0 && vk <= VK_NUMPAD9) return "NUM" + std::to_string(vk - VK_NUMPAD0);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "VK_0x%02X", static_cast<unsigned>(vk));
    return std::string(buf);
}

bool is_injectable_vk(int vk) noexcept {
    return vk >= 1 && vk <= 254 && vk != kVkMWheelUp && vk != kVkMWheelDown;
}

apex::KeyMap parse_autoexec(std::string_view text) {
    apex::KeyMap map;
    // UTF-8 BOM：去掉后再切语句。
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
        text.remove_prefix(3);
    }

    for (const std::vector<std::string>& st : tokenize_statements(text)) {
        if (st.size() < 2) continue;
        const std::string cmd = to_lower(st[0]);
        if (cmd == "unbind") {
            const int vk = key_name_to_vk(st[1]);
            if (vk != 0) map.vk_to_dirs.erase(vk);
            continue;
        }
        if (cmd == "bind" && st.size() >= 3) {
            const int vk = key_name_to_vk(st[1]);
            if (vk == 0) continue;
            std::set<apex::Direction> dirs;
            for (std::size_t t = 2; t < st.size(); ++t) {
                std::string_view actions = st[t];
                std::size_t pos = 0;
                while (pos <= actions.size()) {
                    const std::size_t sep = actions.find(';', pos);
                    const std::string_view piece =
                        sep == std::string_view::npos ? actions.substr(pos) : actions.substr(pos, sep - pos);
                    const apex::Direction d = action_to_direction(piece);
                    if (d != apex::Direction::Count) dirs.insert(d);
                    if (sep == std::string_view::npos) break;
                    pos = sep + 1;
                }
            }
            if (dirs.empty()) map.vk_to_dirs.erase(vk);
            else map.vk_to_dirs[vk] = std::move(dirs);
        }
        // 其他命令不在子集内：忽略。
    }

    // 反向表：仅可注入键盘键；vk_to_dirs 按 VK 升序，emplace 首次写入者胜出（同组取最小 VK）。
    for (const auto& entry : map.vk_to_dirs) {
        if (!is_injectable_vk(entry.first) || entry.second.empty()) continue;
        map.dirs_to_vk.emplace(entry.second, entry.first);
    }
    return map;
}

apex::KeyMap load_autoexec(const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "无法打开身法配置文件: " + path;
        return {};
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) {
        err = "读取身法配置文件失败: " + path;
        return {};
    }
    err.clear();
    return parse_autoexec(text);
}

std::set<int> desired_keys(const apex::KeyMap& map, const std::set<apex::Direction>& dirs) {
    std::set<int> out;
    if (dirs.empty()) return out;

    const int exact = map.key_for(dirs);
    if (is_injectable_vk(exact)) {
        out.insert(exact);
        return out;
    }

    std::set<apex::Direction> remaining = dirs;
    while (!remaining.empty()) {
        int best_vk = 0;
        std::size_t best_size = 0;
        const std::set<apex::Direction>* best_group = nullptr;
        for (const auto& entry : map.dirs_to_vk) {
            const std::set<apex::Direction>& group = entry.first;
            const int vk = entry.second;
            if (!is_injectable_vk(vk) || group.empty()) continue;
            // group 必须是 remaining 的子集，才能只按这一个键而不引入多余方向。
            if (!std::includes(remaining.begin(), remaining.end(), group.begin(), group.end())) continue;
            const std::size_t sz = group.size();
            if (best_group == nullptr || sz > best_size || (sz == best_size && vk < best_vk)) {
                best_vk = vk;
                best_size = sz;
                best_group = &group;
            }
        }
        if (best_group == nullptr) break;  // cfg 无法覆盖剩余方向：尽力而为。
        out.insert(best_vk);
        // 注意：best_group 是 map 里的键，不能把它的迭代器交给另一个 set 的 erase(first,last)
        // （MSVC STL 的区间 erase 只接受本容器迭代器）；按值逐个删除，组最大 5 个方向。
        for (const apex::Direction d : *best_group) remaining.erase(d);
    }
    return out;
}

StrafeController::StrafeController(apex::KeyMap keymap, output::Backend* backend, StrafeOptions options)
    : backend_(backend),
      echo_suppression_(backend != nullptr && backend->kind() == output::BackendKind::Kmnet),
      keymap_(std::move(keymap)),
      enabled_(options.enabled),
      transition_ms_(std::clamp(options.transition_ms, config::kTransitionMsMin, config::kTransitionMsMax)),
      lurch_enabled_(options.lurch_enabled),
      lurch_down_ms_(std::clamp(options.lurch_down_ms, config::kLurchMsMin, config::kLurchMsMax)),
      lurch_up_ms_(std::clamp(options.lurch_up_ms, config::kLurchMsMin, config::kLurchMsMax)),
      turbo_jump_enabled_(options.turbo_jump_enabled),
      turbo_jump_start_delay_ms_(std::clamp(options.turbo_jump_start_delay_ms,
                                            config::kTurboJumpStartDelayMsMin,
                                            config::kTurboJumpStartDelayMsMax)),
      turbo_jump_down_ms_(std::clamp(options.turbo_jump_down_ms, config::kTurboJumpMsMin,
                                     config::kTurboJumpMsMax)),
      turbo_jump_up_ms_(std::clamp(options.turbo_jump_up_ms, config::kTurboJumpMsMin,
                                   config::kTurboJumpMsMax)) {
    log_ = open_emit_log(options.log_path);
    if (log_ != nullptr) {
        emit_log_line(log_, "start keymap_bindings=" + std::to_string(keymap_.vk_to_dirs.size()) +
                                " transition_ms=" + std::to_string(transition_ms_) +
                                " lurch=" + (lurch_enabled_ ? "1" : "0") + " down_ms=" +
                                std::to_string(lurch_down_ms_) + " up_ms=" +
                                std::to_string(lurch_up_ms_) + " turbo=" +
                                (turbo_jump_enabled_ ? "1" : "0") + " start_delay_ms=" +
                                std::to_string(turbo_jump_start_delay_ms_) + " jump_down_ms=" +
                                std::to_string(turbo_jump_down_ms_) + " jump_up_ms=" +
                                std::to_string(turbo_jump_up_ms_) + " backend=" +
                                (backend_ != nullptr ? output::kind_name(backend_->kind()) : "none"));
    }
}

StrafeController::~StrafeController() {
    if (log_ != nullptr) {
        std::fclose(log_);
        log_ = nullptr;
    }
}

void StrafeController::set_keymap(apex::KeyMap keymap) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    keymap_ = std::move(keymap);
}

apex::KeyMap StrafeController::keymap() const {
    std::lock_guard<std::mutex> lk(state_mtx_);
    return keymap_;
}

void StrafeController::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    enabled_ = enabled;
}

bool StrafeController::enabled() const {
    std::lock_guard<std::mutex> lk(state_mtx_);
    return enabled_;
}

void StrafeController::set_timing(int transition_ms, int lurch_down_ms, int lurch_up_ms,
                                  int turbo_jump_start_delay_ms, int turbo_jump_down_ms,
                                  int turbo_jump_up_ms) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    transition_ms_ = std::clamp(transition_ms, config::kTransitionMsMin, config::kTransitionMsMax);
    lurch_down_ms_ = std::clamp(lurch_down_ms, config::kLurchMsMin, config::kLurchMsMax);
    lurch_up_ms_ = std::clamp(lurch_up_ms, config::kLurchMsMin, config::kLurchMsMax);
    turbo_jump_start_delay_ms_ = std::clamp(turbo_jump_start_delay_ms,
                                            config::kTurboJumpStartDelayMsMin,
                                            config::kTurboJumpStartDelayMsMax);
    turbo_jump_down_ms_ =
        std::clamp(turbo_jump_down_ms, config::kTurboJumpMsMin, config::kTurboJumpMsMax);
    turbo_jump_up_ms_ =
        std::clamp(turbo_jump_up_ms, config::kTurboJumpMsMin, config::kTurboJumpMsMax);
}

void StrafeController::push_event(const apex::KeyEvent& ev) {
    std::lock_guard<std::mutex> lk(queue_mtx_);
    queue_.push_back(ev);
}

bool StrafeController::tick(std::uint64_t now_ms) {
    std::deque<apex::KeyEvent> events;
    {
        std::lock_guard<std::mutex> lk(queue_mtx_);
        events.swap(queue_);
    }

    std::lock_guard<std::mutex> lk(state_mtx_);
    std::vector<std::pair<int, bool>> accepted_inputs;  // (vk, down)：仅记录相关物理键，用于发射日志
    for (const apex::KeyEvent& ev : events) {
        if (ev.vk <= 0) continue;
        const bool relevant = ev.vk == 'W' || ev.vk == 'A' || ev.vk == 'S' || ev.vk == 'D' ||
                              ev.vk == VK_SPACE || keymap_.dirs_for(ev.vk) != nullptr;
        if (ev.down) {
            if (held_.count(ev.vk) != 0) continue;  // 自动重复：只记首次按下
            if (echo_suppression_ && sent_.count(ev.vk) != 0) {  // kmnet 注入键的 HID 回声
                if (log_ != nullptr && relevant) {
                    emit_log_line(log_, "input " + vk_name(ev.vk) + " down=1 ignored=echo");
                }
                continue;
            }
            held_.insert(ev.vk);
            if (relevant) accepted_inputs.emplace_back(ev.vk, true);
        } else {
            if (held_.erase(ev.vk) != 0 && relevant) accepted_inputs.emplace_back(ev.vk, false);
        }
    }

    const bool was_lurch_active = lurch_active_;
    const bool was_lurch_phase = lurch_phase_down_;
    const bool was_turbo_active = turbo_jump_active_;
    const bool was_turbo_phase = turbo_jump_phase_down_;
    const bool was_transition_active = transition_active_;
    bool transition_changed = false;
    std::set<apex::Direction> effective_move;  // 当前生效移动方向（不含 JUMP）
    if (!enabled_) {
        dirs_.clear();
        raw_move_dirs_.clear();
        move_dirs_initialized_ = false;
        transition_active_ = false;
        transition_from_dirs_.clear();
        transition_to_dirs_.clear();
        transition_start_ms_ = 0;
        lurch_active_ = false;
        lurch_phase_down_ = false;
        lurch_next_ms_ = 0;
        turbo_jump_active_ = false;
        turbo_jump_phase_down_ = false;
        turbo_jump_next_ms_ = 0;
    } else {
        dirs_ = compute_directions(keymap_, held_);
        // 方向切换过渡：只在移动方向集合（F/B/L/R，排除 JUMP）变化时启动/重置。
        //   新方向 = 本 tick 的物理移动集合；旧方向 = 变化前的物理移动集合（正常为 raw_move_dirs_）。
        //   唯一例外：此前已完全抬起、仍在抬起过渡中（旧物理集合为空但当前仍生效旧过渡），
        //   此时用仍生效的过渡集合衔接（保证“先抬 W 再按 A”仍能先出 WA）。
        //   过渡输出 = 旧 ∪ 新，持续 transition_ms；过渡中变化立刻替换 from/to 并重置计时，
        //   旧计时作废、不排队，也不累积更早的历史方向（如 W→A→D 只保留 A∪D，不残留 W）。
        std::set<apex::Direction> raw_move;
        for (const apex::Direction d : dirs_) {
            if (apex::is_move_direction(d)) raw_move.insert(d);
        }
        if (transition_ms_ <= 0) {
            transition_active_ = false;
            transition_from_dirs_.clear();
            transition_to_dirs_.clear();
            transition_start_ms_ = 0;
            raw_move_dirs_ = raw_move;
            move_dirs_initialized_ = true;
        } else if (!move_dirs_initialized_) {
            // 启用后的首拍 / 重新启用：直接以当前物理移动方向为稳定基准，不从空集合过渡。
            transition_active_ = false;
            transition_from_dirs_.clear();
            transition_to_dirs_.clear();
            transition_start_ms_ = 0;
            raw_move_dirs_ = raw_move;
            move_dirs_initialized_ = true;
        } else if (raw_move != raw_move_dirs_) {
            std::set<apex::Direction> from_dirs;
            if (raw_move_dirs_.empty() && transition_active_) {
                // 旧物理集合已为空：沿用仍在保持的抬起过渡集合，跨拍换向时输出 WA 而不是直接 A。
                from_dirs = transition_from_dirs_;
                from_dirs.insert(transition_to_dirs_.begin(), transition_to_dirs_.end());
            } else {
                // 只取上一拍物理集合，避免把更早的历史方向继续带入（不堆积）。
                from_dirs = raw_move_dirs_;
            }
            transition_from_dirs_ = std::move(from_dirs);
            transition_to_dirs_ = raw_move;
            transition_active_ = true;
            transition_start_ms_ = now_ms;
            raw_move_dirs_ = raw_move;
            transition_changed = true;
        }
        if (transition_active_ &&
            now_ms >= transition_start_ms_ + static_cast<std::uint64_t>(transition_ms_)) {
            transition_active_ = false;
            transition_from_dirs_.clear();
            transition_to_dirs_.clear();
            transition_changed = true;
        }
        if (transition_active_) {
            effective_move = transition_from_dirs_;
            effective_move.insert(transition_to_dirs_.begin(), transition_to_dirs_.end());
        } else {
            effective_move = raw_move;
        }
        // Lurch 状态机：物理 Space 按住（hold）即进入，不是只看按下沿；不受方向键顺序/去抖影响。
        //   进入当拍 = 按下相位；之后每 down_ms 抬起、每 up_ms 按下。松开 Space 立即退出。
        const bool space_down = held_.count(VK_SPACE) != 0;
        if (!lurch_enabled_ || !space_down) {
            lurch_active_ = false;
            lurch_phase_down_ = false;
            lurch_next_ms_ = 0;
        } else if (!lurch_active_) {
            lurch_active_ = true;
            lurch_phase_down_ = true;
            lurch_next_ms_ = now_ms + static_cast<std::uint64_t>(lurch_down_ms_);
        } else if (now_ms >= lurch_next_ms_) {
            lurch_phase_down_ = !lurch_phase_down_;
            lurch_next_ms_ = now_ms + static_cast<std::uint64_t>(
                                          lurch_phase_down_ ? lurch_down_ms_ : lurch_up_ms_);
        }
        // Turbo Jump 状态机（legacy STRAFE_TURBO_JUMP_* 默认节奏）：
        //   按住 Space 先保持 J 按下 start_delay + down_ms（保证第一跳完整），随后按 up_ms / down_ms 连发；
        //   松开 Space 立即停止。与 Lurch 共用 Space hold 触发，但独立计时、互不干扰。
        if (!turbo_jump_enabled_ || !space_down) {
            turbo_jump_active_ = false;
            turbo_jump_phase_down_ = false;
            turbo_jump_next_ms_ = 0;
        } else if (!turbo_jump_active_) {
            turbo_jump_active_ = true;
            turbo_jump_phase_down_ = true;
            turbo_jump_next_ms_ = now_ms +
                                  static_cast<std::uint64_t>(turbo_jump_start_delay_ms_) +
                                  static_cast<std::uint64_t>(turbo_jump_down_ms_);
        } else if (now_ms >= turbo_jump_next_ms_) {
            turbo_jump_phase_down_ = !turbo_jump_phase_down_;
            turbo_jump_next_ms_ = now_ms + static_cast<std::uint64_t>(
                                             turbo_jump_phase_down_ ? turbo_jump_down_ms_
                                                                    : turbo_jump_up_ms_);
        }
    }
    if (log_ != nullptr) {
        for (const auto& [vk, down] : accepted_inputs) {
            emit_log_line(log_, "input " + vk_name(vk) + (down ? " down=1" : " down=0") +
                                    " dirs=" + dirs_text(dirs_));
        }
        if (was_lurch_active != lurch_active_ ||
            (lurch_active_ && was_lurch_phase != lurch_phase_down_)) {
            if (lurch_active_) {
                emit_log_line(log_, std::string("lurch active=1 phase=") +
                                        (lurch_phase_down_ ? "down" : "up") +
                                        " dirs=" + dirs_text(dirs_));
            } else {
                emit_log_line(log_, "lurch active=0 phase=off dirs=" + dirs_text(dirs_));
            }
        }
        if (transition_changed || was_transition_active != transition_active_) {
            if (transition_active_) {
                emit_log_line(log_, "transition active=1 from=" + dirs_text(transition_from_dirs_) +
                                        " to=" + dirs_text(transition_to_dirs_) +
                                        " dirs=" + dirs_text(effective_move));
            } else {
                emit_log_line(log_, "transition active=0 dirs=" + dirs_text(raw_move_dirs_));
            }
        }
        if (was_turbo_active != turbo_jump_active_ ||
            (turbo_jump_active_ && was_turbo_phase != turbo_jump_phase_down_)) {
            if (turbo_jump_active_) {
                emit_log_line(log_, std::string("jumpauto active=1 phase=") +
                                        (turbo_jump_phase_down_ ? "down" : "up") +
                                        " dirs=" + dirs_text(dirs_));
            } else {
                emit_log_line(log_, std::string("jumpauto active=0 phase=off dirs=") +
                                        dirs_text(dirs_));
            }
        }
    }
    ticked_ = true;
    last_tick_ms_ = now_ms;

    if (backend_ == nullptr) return false;

    const auto emit_context = [&]() {
        return std::string(" | trans=") + (transition_active_ ? "1" : "0") +
               " move=" + dirs_text(effective_move) +
               " | lurch=" + (lurch_active_ ? "1" : "0") + " phase=" +
               (lurch_active_ ? (lurch_phase_down_ ? "down" : "up") : "off") +
               " jumpauto=" + (turbo_jump_active_ ? "1" : "0") + " jphase=" +
               (turbo_jump_active_ ? (turbo_jump_phase_down_ ? "down" : "up") : "off") +
               " dirs=" + dirs_text(dirs_) + " sent=" + keys_text(sent_);
    };
    const auto log_emit = [&](int vk, bool down, bool ok) {
        if (log_ == nullptr) return;
        emit_log_line(log_, "emit " + vk_name(vk) + " down=" + (down ? "1" : "0") + " ok=" +
                                (ok ? "1" : "0") + emit_context());
    };

    // 期望输出键 -> 去掉物理按住的键（游戏已直接收到该物理键，不重复注入）。
    std::set<int> target;
    if (enabled_) {
        std::set<int> want;
        // 移动键：方向取当前过渡并集或稳定新方向；Lurch 激活时只在“按下相位”输出。
        if (!lurch_active_ || lurch_phase_down_) {
            want = desired_keys(keymap_, effective_move);
        }
        // 跳跃键：Turbo Jump 激活时只在“按下相位”输出（由连发状态机决定）；否则按住 Space 即保持 J。
        if (dirs_.count(apex::Direction::JUMP) != 0 &&
            (!turbo_jump_active_ || turbo_jump_phase_down_)) {
            const std::set<int> jump_keys = desired_keys(keymap_, {apex::Direction::JUMP});
            want.insert(jump_keys.begin(), jump_keys.end());
        }
        for (const int vk : want) {
            if (held_.count(vk) == 0) target.insert(vk);
        }
    }

    bool sent_any = false;
    // 先抬后按；全部按 VK 升序。
    for (auto it = sent_.begin(); it != sent_.end();) {
        if (target.find(*it) == target.end()) {
            const int vk = *it;
            const bool ok = backend_->key(vk, false);
            if (ok) {
                it = sent_.erase(it);
                sent_any = true;
            } else {
                ++it;  // 失败不记账，下次 tick 重试
            }
            log_emit(vk, false, ok);
        } else {
            ++it;
        }
    }
    for (const int vk : target) {
        if (sent_.find(vk) != sent_.end()) continue;
        const bool ok = backend_->key(vk, true);
        if (ok) {
            sent_.insert(vk);
            sent_any = true;
        }
        log_emit(vk, true, ok);
    }
    return sent_any;
}

void StrafeController::run() {
    while (!stop_.load(std::memory_order_acquire)) {
        tick(steady_now_ms());
        std::unique_lock<std::mutex> lk(run_mtx_);
        run_cv_.wait_for(lk, std::chrono::milliseconds(2),
                         [this]() { return stop_.load(std::memory_order_acquire); });
    }

    // 退出清理：尽力抬起本控制器注入过的全部键，避免卡键。
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (backend_ != nullptr) {
        for (auto it = sent_.begin(); it != sent_.end();) {
            const int vk = *it;
            const bool ok = backend_->key(vk, false);
            if (ok) it = sent_.erase(it);
            else ++it;
            if (log_ != nullptr) {
                emit_log_line(log_, "emit " + vk_name(vk) + " down=0 ok=" + (ok ? "1" : "0") +
                                        " cleanup=1");
            }
        }
    } else {
        sent_.clear();
    }
    dirs_.clear();
    raw_move_dirs_.clear();
    move_dirs_initialized_ = false;
    transition_active_ = false;
    transition_from_dirs_.clear();
    transition_to_dirs_.clear();
    transition_start_ms_ = 0;
}

void StrafeController::request_stop() {
    stop_.store(true, std::memory_order_release);
    run_cv_.notify_all();
}

bool StrafeController::stop_requested() const noexcept {
    return stop_.load(std::memory_order_acquire);
}

StrafeSnapshot StrafeController::snapshot() const {
    std::lock_guard<std::mutex> lk(state_mtx_);
    StrafeSnapshot s;
    s.enabled = enabled_;
    s.directions = dirs_;
    s.injected_keys = sent_;
    s.lurch_active = lurch_active_;
    s.lurch_phase_down = lurch_phase_down_;
    s.turbo_jump_active = turbo_jump_active_;
    s.turbo_jump_phase_down = turbo_jump_phase_down_;
    s.transition_active = transition_active_;
    s.effective_move_directions = raw_move_dirs_;
    if (transition_active_) {
        s.transition_directions = transition_from_dirs_;
        s.transition_directions.insert(transition_to_dirs_.begin(), transition_to_dirs_.end());
        s.effective_move_directions = s.transition_directions;
    }
    return s;
}

}  // namespace strafe
