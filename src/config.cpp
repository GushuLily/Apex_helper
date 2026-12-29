#include "config.hpp"
#include "types.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>

#include <windows.h>

namespace config {
namespace {

using json = nlohmann::json;

// UTF-8 std::string <-> std::filesystem::path（Windows 下 path 原生为 UTF-16，避免 ANSI 代码页丢字）。
std::filesystem::path u8_path(const std::string& s) {
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

std::string to_u8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

// 缺字段 / null / 类型不符 -> 默认值（类型不符不视为致命错误）。
template <typename T>
T get_or(const json& j, const char* key, const T& def) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    try {
        return it->get<T>();
    } catch (...) {
        return def;
    }
}

// 布尔字段兼容 JSON true/false 与 0/1。
bool get_bool(const json& j, const char* key, bool def) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    try {
        if (it->is_boolean()) return it->get<bool>();
        if (it->is_number_integer()) return it->get<long long>() != 0;
    } catch (...) {
    }
    return def;
}

// 非有限浮点（NaN/Inf，不能从标准 JSON 解析，但 clamp 可能被直接调用）回退默认值。
double clamp_d(double v, double lo, double hi, double def) noexcept {
    if (!std::isfinite(v)) return def;
    return std::clamp(v, lo, hi);
}

void valid_enum(std::string& s, std::initializer_list<const char*> allowed,
                const std::string& def) {
    for (const char* a : allowed) {
        if (s == a) return;
    }
    s = def;
}

json to_json(const AppConfig& c) {
    json j;
    j["model_path"] = c.model_path;
    j["input_255"] = c.input_255;
    j["provider"] = c.provider;
    j["dml_device_id"] = c.dml_device_id;
    j["conf_threshold"] = c.conf_threshold;
    j["target_fps"] = c.target_fps;

    // 新语义主键：检测区域边长。旧键仅作降级兼容镜像（按旧 ROI 公式反算，保持旧版本看到的 ROI 一致）。
    j["roi_side_px"] = c.roi_side_px;
    j["fov_radius_px"] = apex::legacy_fov_from_roi_side(c.roi_side_px);
    j["aim_strength"] = c.aim_strength;
    j["smoothing"] = c.smoothing;
    j["trigger_vk"] = c.trigger_vk;
    j["bone_preference"] = c.bone_preference;

    j["strafe_enabled"] = c.strafe_enabled;
    j["strafe_cfg_path"] = c.strafe_cfg_path;
    j["transition_ms"] = c.transition_ms;
    j["lurch_down_ms"] = c.lurch_down_ms;
    j["lurch_up_ms"] = c.lurch_up_ms;
    j["turbo_jump_start_delay_ms"] = c.turbo_jump_start_delay_ms;
    j["turbo_jump_down_ms"] = c.turbo_jump_down_ms;
    j["turbo_jump_up_ms"] = c.turbo_jump_up_ms;

    j["output_backend"] = c.output_backend;
    j["kmnet_ip"] = c.kmnet_ip;
    j["kmnet_port"] = c.kmnet_port;
    j["kmnet_mac"] = c.kmnet_mac;

    j["overlay_hotkey_vk"] = c.overlay_hotkey_vk;
    j["ui_scale"] = c.ui_scale;
    return j;
}

}  // namespace

AppConfig default_config() { return AppConfig{}; }

void clamp(AppConfig& c) {
    const AppConfig d{};

    valid_enum(c.provider, {"auto", "directml", "cpu"}, d.provider);
    valid_enum(c.bone_preference, {"head", "chest"}, d.bone_preference);
    valid_enum(c.output_backend, {"kmnet", "sendinput"}, d.output_backend);

    if (c.model_path.empty()) c.model_path = d.model_path;
    if (c.strafe_cfg_path.empty()) c.strafe_cfg_path = d.strafe_cfg_path;
    if (c.kmnet_ip.empty()) c.kmnet_ip = d.kmnet_ip;
    if (c.kmnet_mac.empty()) c.kmnet_mac = d.kmnet_mac;

    c.dml_device_id = std::clamp(c.dml_device_id, 0, 16);
    c.conf_threshold = clamp_d(c.conf_threshold, 0.01, 0.99, d.conf_threshold);
    c.target_fps = std::clamp(c.target_fps, kTargetFpsMin, kTargetFpsMax);

    c.roi_side_px = std::clamp(c.roi_side_px, apex::kRoiSideMinPx, apex::kRoiSideMaxPx);
    c.aim_strength = clamp_d(c.aim_strength, 0.05, 1.0, d.aim_strength);
    c.smoothing = clamp_d(c.smoothing, 0.05, 0.95, d.smoothing);
    c.trigger_vk = std::clamp(c.trigger_vk, 0, 254);

    c.transition_ms = std::clamp(c.transition_ms, kTransitionMsMin, kTransitionMsMax);
    c.lurch_down_ms = std::clamp(c.lurch_down_ms, kLurchMsMin, kLurchMsMax);
    c.lurch_up_ms = std::clamp(c.lurch_up_ms, kLurchMsMin, kLurchMsMax);
    c.turbo_jump_start_delay_ms =
        std::clamp(c.turbo_jump_start_delay_ms, kTurboJumpStartDelayMsMin, kTurboJumpStartDelayMsMax);
    c.turbo_jump_down_ms = std::clamp(c.turbo_jump_down_ms, kTurboJumpMsMin, kTurboJumpMsMax);
    c.turbo_jump_up_ms = std::clamp(c.turbo_jump_up_ms, kTurboJumpMsMin, kTurboJumpMsMax);

    c.kmnet_port = std::clamp(c.kmnet_port, 1, 65535);
    c.overlay_hotkey_vk = std::clamp(c.overlay_hotkey_vk, 0, 254);
    c.ui_scale = clamp_d(c.ui_scale, 0.5, 3.0, d.ui_scale);
}

bool load_config(const std::string& path, AppConfig& out, std::string& err) {
    err.clear();
    out = AppConfig{};  // 任何失败路径都回退默认值

    std::ifstream f(u8_path(path), std::ios::binary);
    if (!f) {
        err = "cannot open config: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();

    // 容忍 UTF-8 BOM。
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }

    const json j = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded()) {
        err = "invalid JSON in config: " + path;
        return false;
    }
    if (!j.is_object()) {
        err = "config root is not a JSON object: " + path;
        return false;
    }

    AppConfig c;  // 缺失字段保留默认值
    c.model_path = get_or(j, "model_path", c.model_path);
    c.input_255 = get_bool(j, "input_255", c.input_255);
    c.provider = get_or(j, "provider", c.provider);
    c.dml_device_id = get_or(j, "dml_device_id", c.dml_device_id);
    c.conf_threshold = get_or(j, "conf_threshold", c.conf_threshold);
    c.target_fps = get_or(j, "target_fps", c.target_fps);

    // 新键优先；缺失/类型不符时按旧键迁移（保留旧配置的检测区域大小）；两者都不可用时保留默认 608。
    {
        bool have_roi = false;
        const auto it_roi = j.find("roi_side_px");
        if (it_roi != j.end() && it_roi->is_number()) {
            try {
                const double v = it_roi->get<double>();
                if (std::isfinite(v)) {
                    // 先夹到合法区间再取整，避免极端大数/小数在 lround 时溢出。
                    c.roi_side_px = static_cast<int>(std::lround(std::clamp(
                        v, static_cast<double>(apex::kRoiSideMinPx),
                        static_cast<double>(apex::kRoiSideMaxPx))));
                    have_roi = true;
                }
            } catch (...) {
            }
        }
        if (!have_roi) {
            const auto it_fov = j.find("fov_radius_px");
            if (it_fov != j.end() && it_fov->is_number()) {
                try {
                    c.roi_side_px = apex::legacy_fov_to_roi_side(it_fov->get<double>());
                } catch (...) {
                }
            }
        }
    }
    c.aim_strength = get_or(j, "aim_strength", c.aim_strength);
    c.smoothing = get_or(j, "smoothing", c.smoothing);
    c.trigger_vk = get_or(j, "trigger_vk", c.trigger_vk);
    c.bone_preference = get_or(j, "bone_preference", c.bone_preference);

    c.strafe_enabled = get_bool(j, "strafe_enabled", c.strafe_enabled);
    c.strafe_cfg_path = get_or(j, "strafe_cfg_path", c.strafe_cfg_path);
    c.transition_ms = get_or(j, "transition_ms", c.transition_ms);
    c.lurch_down_ms = get_or(j, "lurch_down_ms", c.lurch_down_ms);
    c.lurch_up_ms = get_or(j, "lurch_up_ms", c.lurch_up_ms);
    c.turbo_jump_start_delay_ms =
        get_or(j, "turbo_jump_start_delay_ms", c.turbo_jump_start_delay_ms);
    c.turbo_jump_down_ms = get_or(j, "turbo_jump_down_ms", c.turbo_jump_down_ms);
    c.turbo_jump_up_ms = get_or(j, "turbo_jump_up_ms", c.turbo_jump_up_ms);

    c.output_backend = get_or(j, "output_backend", c.output_backend);
    c.kmnet_ip = get_or(j, "kmnet_ip", c.kmnet_ip);
    c.kmnet_port = get_or(j, "kmnet_port", c.kmnet_port);
    c.kmnet_mac = get_or(j, "kmnet_mac", c.kmnet_mac);

    c.overlay_hotkey_vk = get_or(j, "overlay_hotkey_vk", c.overlay_hotkey_vk);
    c.ui_scale = get_or(j, "ui_scale", c.ui_scale);

    clamp(c);
    out = c;
    return true;
}

bool save_config(const std::string& path, const AppConfig& cfg, std::string& err) {
    err.clear();
    AppConfig sanitized = cfg;
    clamp(sanitized);

    std::string text;
    try {
        text = to_json(sanitized).dump(2);
    } catch (const std::exception& e) {
        err = std::string("failed to serialize config: ") + e.what();
        return false;
    }
    text.push_back('\n');

    std::ofstream f(u8_path(path), std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write config: " + path;
        return false;
    }
    f << text;
    f.flush();
    if (!f) {
        err = "failed to write config: " + path;
        return false;
    }
    return true;
}

std::string exe_dir() {
    std::wstring buf(260, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) return ".";
        if (n < buf.size() || buf.size() >= 32768) {
            buf.resize(n);
            break;
        }
        buf.resize(buf.size() * 2);
    }
    const std::filesystem::path p(buf);
    if (p.parent_path().empty()) return ".";
    return to_u8(p.parent_path());
}

std::string config_path() { return resolve_path(exe_dir(), "config.json"); }

bool load_app_config(AppConfig& out, std::string& err) {
    return load_config(config_path(), out, err);
}

bool save_app_config(const AppConfig& cfg, std::string& err) {
    return save_config(config_path(), cfg, err);
}

std::string resolve_path(const std::string& base_dir, const std::string& p) {
    if (p.empty()) return p;
    const std::filesystem::path pp = u8_path(p);
    if (pp.is_absolute()) return p;
    if (base_dir.empty()) return p;
    return to_u8(u8_path(base_dir) / pp);
}

}  // namespace config
