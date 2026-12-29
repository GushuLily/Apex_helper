#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "config.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

namespace {

// 每个用例使用独立的临时文件，析构时清理。
struct TempJson {
    std::filesystem::path path;

    explicit TempJson(const char* tag) {
        static std::atomic<unsigned> seq{0};
        const std::string name = std::string("apex_config_test_") + tag + "_" +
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

    std::string read() const {
        std::ifstream f(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
};

const config::AppConfig& defaults() {
    static const config::AppConfig c = config::default_config();
    return c;
}

}  // namespace

TEST_CASE("config: 默认值") {
    const config::AppConfig c = config::default_config();

    CHECK(c.model_path == "apex_v26m_416_fp16.onnx");
    CHECK(c.input_255 == false);
    CHECK(c.provider == "auto");
    CHECK(c.dml_device_id == 0);
    CHECK(c.conf_threshold == doctest::Approx(0.5));
    CHECK(c.target_fps == 240);

    CHECK(c.roi_side_px == 608);  // 旧默认 fov=200 -> align32(2*200+192)=608
    CHECK(c.aim_strength == doctest::Approx(0.35));
    CHECK(c.smoothing == doctest::Approx(0.35));
    CHECK(c.trigger_vk == 0x06);  // VK_XBUTTON2
    CHECK(c.bone_preference == "head");

    CHECK(c.strafe_enabled == true);
    CHECK(c.strafe_cfg_path == "autoexec.cfg");
    CHECK(c.transition_ms == 50);
    CHECK(c.lurch_down_ms == 30);
    CHECK(c.lurch_up_ms == 20);
    CHECK(c.turbo_jump_start_delay_ms == 150);
    CHECK(c.turbo_jump_down_ms == 13);
    CHECK(c.turbo_jump_up_ms == 11);

    CHECK(c.output_backend == "kmnet");
    CHECK(c.kmnet_ip == "192.168.2.188");
    CHECK(c.kmnet_port == 4240);
    CHECK(c.kmnet_mac == "B1D97019");

    CHECK(c.overlay_hotkey_vk == 0x2D);  // VK_INSERT
    CHECK(c.ui_scale == doctest::Approx(1.0));

    // 默认值必须是 clamp 的不动点。
    config::AppConfig clamped = c;
    config::clamp(clamped);
    CHECK(clamped.model_path == c.model_path);
    CHECK(clamped.provider == c.provider);
    CHECK(clamped.conf_threshold == doctest::Approx(c.conf_threshold));
    CHECK(clamped.target_fps == c.target_fps);
    CHECK(clamped.roi_side_px == c.roi_side_px);
    CHECK(clamped.aim_strength == doctest::Approx(c.aim_strength));
    CHECK(clamped.smoothing == doctest::Approx(c.smoothing));
    CHECK(clamped.trigger_vk == c.trigger_vk);
    CHECK(clamped.bone_preference == c.bone_preference);
    CHECK(clamped.strafe_cfg_path == c.strafe_cfg_path);
    CHECK(clamped.transition_ms == c.transition_ms);
    CHECK(clamped.lurch_down_ms == c.lurch_down_ms);
    CHECK(clamped.lurch_up_ms == c.lurch_up_ms);
    CHECK(clamped.turbo_jump_start_delay_ms == c.turbo_jump_start_delay_ms);
    CHECK(clamped.turbo_jump_down_ms == c.turbo_jump_down_ms);
    CHECK(clamped.turbo_jump_up_ms == c.turbo_jump_up_ms);
    CHECK(clamped.output_backend == c.output_backend);
    CHECK(clamped.kmnet_ip == c.kmnet_ip);
    CHECK(clamped.kmnet_port == c.kmnet_port);
    CHECK(clamped.kmnet_mac == c.kmnet_mac);
    CHECK(clamped.overlay_hotkey_vk == c.overlay_hotkey_vk);
    CHECK(clamped.ui_scale == doctest::Approx(c.ui_scale));
}

TEST_CASE("config: save -> load 全字段往返一致") {
    TempJson tf("roundtrip");

    config::AppConfig in = config::default_config();
    in.model_path = "C:/models/custom.onnx";
    in.input_255 = true;
    in.provider = "cpu";
    in.dml_device_id = 2;
    in.conf_threshold = 0.72;
    in.target_fps = 300;

    in.roi_side_px = 420;
    in.aim_strength = 0.6;
    in.smoothing = 0.6;
    in.trigger_vk = 0x05;  // VK_XBUTTON1
    in.bone_preference = "chest";

    in.strafe_enabled = false;
    in.strafe_cfg_path = "cfg/custom.cfg";
    in.transition_ms = 75;
    in.lurch_down_ms = 42;
    in.lurch_up_ms = 28;
    in.turbo_jump_start_delay_ms = 180;
    in.turbo_jump_down_ms = 20;
    in.turbo_jump_up_ms = 17;

    in.output_backend = "sendinput";
    in.kmnet_ip = "10.0.0.7";
    in.kmnet_port = 12345;
    in.kmnet_mac = "A1B2C3D4";

    in.overlay_hotkey_vk = 0x24;  // VK_HOME
    in.ui_scale = 1.25;

    std::string err = "stale";
    REQUIRE(config::save_config(tf.str(), in, err));
    CHECK(err.empty());

    // 落盘格式：无 BOM、以 '{' 开头、含 snake_case 键、末尾换行。
    const std::string body = tf.read();
    REQUIRE_FALSE(body.empty());
    CHECK(static_cast<unsigned char>(body[0]) == '{');
    CHECK(body.find("\"model_path\"") != std::string::npos);
    CHECK(body.find("\"C:/models/custom.onnx\"") != std::string::npos);
    CHECK(body.find("strafe_socd_enabled") == std::string::npos);  // SOCD 配置项已删除
    CHECK(body.find("max_strength") == std::string::npos);         // 已收敛为 4 个瞄准参数
    CHECK(body.find("nms_iou") == std::string::npos);
    CHECK(body.find("target_class_priority") == std::string::npos);
    CHECK(body.find("\"aim_strength\"") != std::string::npos);
    CHECK(body.find("\"roi_side_px\"") != std::string::npos);
    CHECK(body.find("\"roi_side_px\": 420") != std::string::npos);
    CHECK(body.find("\"fov_radius_px\"") != std::string::npos);  // 旧版本兼容镜像
    CHECK(body.find("\"fov_radius_px\": 114") != std::string::npos);  // (420-192)/2
    CHECK(body.find("\"target_fps\"") != std::string::npos);
    CHECK(body.find("\"transition_ms\"") != std::string::npos);
    CHECK(body.find("\"lurch_down_ms\"") != std::string::npos);
    CHECK(body.find("\"lurch_up_ms\"") != std::string::npos);
    CHECK(body.find("\"turbo_jump_start_delay_ms\"") != std::string::npos);
    CHECK(body.find("\"turbo_jump_down_ms\"") != std::string::npos);
    CHECK(body.find("\"turbo_jump_up_ms\"") != std::string::npos);
    CHECK(body.back() == '\n');

    config::AppConfig out = config::default_config();
    out.model_path = "dirty";
    out.provider = "auto";
    out.kmnet_port = 1;
    err = "stale";
    REQUIRE(config::load_config(tf.str(), out, err));
    CHECK(err.empty());

    CHECK(out.model_path == "C:/models/custom.onnx");
    CHECK(out.input_255 == true);
    CHECK(out.provider == "cpu");
    CHECK(out.dml_device_id == 2);
    CHECK(out.conf_threshold == doctest::Approx(0.72));
    CHECK(out.target_fps == 300);

    CHECK(out.roi_side_px == 420);
    CHECK(out.aim_strength == doctest::Approx(0.6));
    CHECK(out.smoothing == doctest::Approx(0.6));
    CHECK(out.trigger_vk == 0x05);
    CHECK(out.bone_preference == "chest");

    CHECK(out.strafe_enabled == false);
    CHECK(out.strafe_cfg_path == "cfg/custom.cfg");
    CHECK(out.transition_ms == 75);
    CHECK(out.lurch_down_ms == 42);
    CHECK(out.lurch_up_ms == 28);
    CHECK(out.turbo_jump_start_delay_ms == 180);
    CHECK(out.turbo_jump_down_ms == 20);
    CHECK(out.turbo_jump_up_ms == 17);

    CHECK(out.output_backend == "sendinput");
    CHECK(out.kmnet_ip == "10.0.0.7");
    CHECK(out.kmnet_port == 12345);
    CHECK(out.kmnet_mac == "A1B2C3D4");

    CHECK(out.overlay_hotkey_vk == 0x24);
    CHECK(out.ui_scale == doctest::Approx(1.25));
}

TEST_CASE("config: 文件不存在 -> false 且输出重置为默认值") {
    TempJson tf("missing");

    config::AppConfig c = config::default_config();
    c.provider = "cpu";
    c.aim_strength = 0.6;
    c.output_backend = "sendinput";
    c.kmnet_port = 123;
    c.strafe_enabled = false;

    std::string err = "stale";
    CHECK_FALSE(config::load_config(tf.str(), c, err));
    CHECK_FALSE(err.empty());

    CHECK(c.provider == defaults().provider);
    CHECK(c.aim_strength == doctest::Approx(defaults().aim_strength));
    CHECK(c.output_backend == defaults().output_backend);
    CHECK(c.kmnet_port == defaults().kmnet_port);
    CHECK(c.strafe_enabled == defaults().strafe_enabled);
}

TEST_CASE("config: 坏 JSON 回退默认值") {
    TempJson tf("badjson");
    tf.write("{ this is not : valid json ]]]");

    config::AppConfig c = config::default_config();
    c.provider = "cpu";
    c.aim_strength = 0.6;
    c.strafe_enabled = false;
    c.trigger_vk = 1;
    c.kmnet_ip = "1.2.3.4";

    std::string err = "stale";
    CHECK_FALSE(config::load_config(tf.str(), c, err));
    CHECK_FALSE(err.empty());

    CHECK(c.model_path == defaults().model_path);
    CHECK(c.provider == defaults().provider);
    CHECK(c.aim_strength == doctest::Approx(defaults().aim_strength));
    CHECK(c.strafe_enabled == defaults().strafe_enabled);
    CHECK(c.trigger_vk == defaults().trigger_vk);
    CHECK(c.kmnet_ip == defaults().kmnet_ip);
    CHECK(c.output_backend == defaults().output_backend);
}

TEST_CASE("config: 空文件与根不是对象 -> false 且回退默认值") {
    TempJson tf("nonobject");
    std::string err;

    for (const char* text : {"", "   \n", "[1, 2, 3]", "\"just a string\"", "null", "42"}) {
        tf.write(text);
        config::AppConfig c = config::default_config();
        c.provider = "directml";
        c.roi_side_px = 5;
        err.clear();
        CHECK_FALSE(config::load_config(tf.str(), c, err));
        CHECK_FALSE(err.empty());
        CHECK(c.provider == defaults().provider);
        CHECK(c.roi_side_px == defaults().roi_side_px);
    }
}

TEST_CASE("config: 缺失字段保留默认、未知字段忽略、类型不符回退") {
    TempJson tf("partial");
    tf.write(R"({
        "provider": "directml",
        "aim_strength": 0.6,
        "bone_preference": "chest",
        "strafe_enabled": false,
        "input_255": 1,
        "unknown_key": {"nested": [1, 2, 3]},
        "ui_scale": "big",
        "conf_threshold": null
    })");

    config::AppConfig c;
    std::string err;
    REQUIRE(config::load_config(tf.str(), c, err));
    CHECK(err.empty());

    CHECK(c.provider == "directml");
    CHECK(c.aim_strength == doctest::Approx(0.6));
    CHECK(c.bone_preference == "chest");
    CHECK(c.strafe_enabled == false);
    CHECK(c.input_255 == true);                  // 布尔兼容 0/1
    CHECK(c.ui_scale == doctest::Approx(1.0));   // 类型不符 -> 默认
    CHECK(c.conf_threshold == doctest::Approx(0.5));  // null -> 默认
    CHECK(c.model_path == "apex_v26m_416_fp16.onnx");  // 缺失 -> 默认
    CHECK(c.output_backend == "kmnet");          // 缺失 -> 默认（kmnet 为主）
    CHECK(c.roi_side_px == 608);
    CHECK(c.kmnet_port == 4240);
    CHECK(c.transition_ms == defaults().transition_ms);
    CHECK(c.lurch_down_ms == defaults().lurch_down_ms);
    CHECK(c.lurch_up_ms == defaults().lurch_up_ms);
    CHECK(c.turbo_jump_start_delay_ms == defaults().turbo_jump_start_delay_ms);
    CHECK(c.turbo_jump_down_ms == defaults().turbo_jump_down_ms);
    CHECK(c.turbo_jump_up_ms == defaults().turbo_jump_up_ms);
}

TEST_CASE("config: 非法枚举/越界值在加载时被 clamp") {
    TempJson tf("clamp_load");
    tf.write(R"({
        "provider": "cuda",
        "bone_preference": "tail",
        "output_backend": "tcp",
        "conf_threshold": 5.0,
        "target_fps": 5000,
        "dml_device_id": 99,
        "roi_side_px": 5,
        "aim_strength": 2.0,
        "smoothing": 7.0,
        "trigger_vk": 5000,
        "kmnet_port": 70000,
        "overlay_hotkey_vk": -7,
        "ui_scale": 99.0,
        "transition_ms": 999,
        "lurch_down_ms": 0,
        "lurch_up_ms": 999,
        "turbo_jump_start_delay_ms": 10,
        "turbo_jump_down_ms": 1,
        "turbo_jump_up_ms": 500,
        "model_path": "",
        "strafe_cfg_path": "",
        "kmnet_ip": "",
        "kmnet_mac": ""
    })");

    config::AppConfig c;
    std::string err;
    REQUIRE(config::load_config(tf.str(), c, err));

    CHECK(c.provider == "auto");
    CHECK(c.bone_preference == "head");
    CHECK(c.output_backend == "kmnet");
    CHECK(c.conf_threshold == doctest::Approx(0.99));
    CHECK(c.target_fps == 500);
    CHECK(c.dml_device_id == 16);
    CHECK(c.roi_side_px == 100);
    CHECK(c.aim_strength == doctest::Approx(1.0));
    CHECK(c.smoothing == doctest::Approx(0.95));
    CHECK(c.trigger_vk == 254);
    CHECK(c.kmnet_port == 65535);
    CHECK(c.overlay_hotkey_vk == 0);
    CHECK(c.ui_scale == doctest::Approx(3.0));
    CHECK(c.transition_ms == 200);
    CHECK(c.lurch_down_ms == 5);
    CHECK(c.lurch_up_ms == 100);
    CHECK(c.turbo_jump_start_delay_ms == 50);
    CHECK(c.turbo_jump_down_ms == 5);
    CHECK(c.turbo_jump_up_ms == 100);
    CHECK(c.model_path == defaults().model_path);
    CHECK(c.strafe_cfg_path == defaults().strafe_cfg_path);
    CHECK(c.kmnet_ip == defaults().kmnet_ip);
    CHECK(c.kmnet_mac == defaults().kmnet_mac);
}

TEST_CASE("config: clamp 处理非有限浮点与非正取值") {
    config::AppConfig c = config::default_config();
    c.smoothing = std::numeric_limits<double>::quiet_NaN();
    c.aim_strength = std::numeric_limits<double>::infinity();
    c.ui_scale = std::numeric_limits<double>::quiet_NaN();
    c.roi_side_px = -100;
    c.trigger_vk = -1;
    c.dml_device_id = -3;
    c.target_fps = -5;

    config::clamp(c);
    CHECK(c.smoothing == doctest::Approx(0.35));
    CHECK(c.aim_strength == doctest::Approx(0.35));
    CHECK(c.roi_side_px == 100);
    CHECK(c.ui_scale == doctest::Approx(1.0));
    CHECK(c.trigger_vk == 0);
    CHECK(c.dml_device_id == 0);
    CHECK(c.target_fps == 30);

    // 下界夹紧。
    c = config::default_config();
    c.roi_side_px = 0;
    c.aim_strength = 0.0;
    c.smoothing = 0.0;
    c.conf_threshold = 0.0;
    c.ui_scale = 0.1;
    c.kmnet_port = 0;
    config::clamp(c);
    CHECK(c.roi_side_px == 100);
    CHECK(c.aim_strength == doctest::Approx(0.05));
    CHECK(c.smoothing == doctest::Approx(0.05));
    CHECK(c.conf_threshold == doctest::Approx(0.01));
    CHECK(c.ui_scale == doctest::Approx(0.5));
    CHECK(c.kmnet_port == 1);
}

TEST_CASE("config: 保存时先 clamp 副本再落盘，不修改调用方") {
    TempJson tf("save_clamp");

    config::AppConfig c = config::default_config();
    c.roi_side_px = 99999;
    c.smoothing = 7.0;
    c.output_backend = "bogus";
    c.trigger_vk = 5000;
    c.kmnet_port = 70000;
    c.transition_ms = -30;
    c.lurch_down_ms = 1000;
    c.lurch_up_ms = -1;
    c.turbo_jump_start_delay_ms = 9000;
    c.turbo_jump_down_ms = 0;
    c.turbo_jump_up_ms = 999;

    std::string err;
    REQUIRE(config::save_config(tf.str(), c, err));
    CHECK(err.empty());
    CHECK(c.roi_side_px == 99999);  // 调用方不变
    CHECK(c.transition_ms == -30);  // 调用方不变

    config::AppConfig loaded;
    REQUIRE(config::load_config(tf.str(), loaded, err));
    CHECK(loaded.roi_side_px == 1152);  // ROI 上限 1152（兼容镜像 fov=480）
    CHECK(loaded.smoothing == doctest::Approx(0.95));
    CHECK(loaded.output_backend == "kmnet");
    CHECK(loaded.trigger_vk == 254);
    CHECK(loaded.kmnet_port == 65535);
    CHECK(loaded.transition_ms == 0);
    CHECK(loaded.lurch_down_ms == 100);
    CHECK(loaded.lurch_up_ms == 5);
    CHECK(loaded.turbo_jump_start_delay_ms == 500);
    CHECK(loaded.turbo_jump_down_ms == 5);
    CHECK(loaded.turbo_jump_up_ms == 100);
}

TEST_CASE("config: 身法节奏边界值接受、类型不符保留默认") {
    TempJson tf("strafe_timing");

    tf.write(R"({
        "transition_ms": 0,
        "lurch_down_ms": 100,
        "lurch_up_ms": 5,
        "turbo_jump_start_delay_ms": 500,
        "turbo_jump_down_ms": 100,
        "turbo_jump_up_ms": 5
    })");
    config::AppConfig c;
    std::string err;
    REQUIRE(config::load_config(tf.str(), c, err));
    CHECK(c.transition_ms == 0);
    CHECK(c.lurch_down_ms == 100);
    CHECK(c.lurch_up_ms == 5);
    CHECK(c.turbo_jump_start_delay_ms == 500);
    CHECK(c.turbo_jump_down_ms == 100);
    CHECK(c.turbo_jump_up_ms == 5);

    tf.write(R"({
        "transition_ms": "slow",
        "lurch_down_ms": null,
        "lurch_up_ms": "fast",
        "turbo_jump_start_delay_ms": [],
        "turbo_jump_down_ms": [],
        "turbo_jump_up_ms": {}
    })");
    REQUIRE(config::load_config(tf.str(), c, err));
    CHECK(c.transition_ms == defaults().transition_ms);
    CHECK(c.lurch_down_ms == defaults().lurch_down_ms);
    CHECK(c.lurch_up_ms == defaults().lurch_up_ms);
    CHECK(c.turbo_jump_start_delay_ms == defaults().turbo_jump_start_delay_ms);
    CHECK(c.turbo_jump_down_ms == defaults().turbo_jump_down_ms);
    CHECK(c.turbo_jump_up_ms == defaults().turbo_jump_up_ms);
}

TEST_CASE("config: 容忍 UTF-8 BOM") {
    TempJson tf("bom");

    config::AppConfig in = config::default_config();
    in.provider = "cpu";
    std::string err;
    REQUIRE(config::save_config(tf.str(), in, err));

    tf.write(std::string("\xEF\xBB\xBF") + tf.read());

    config::AppConfig loaded;
    REQUIRE(config::load_config(tf.str(), loaded, err));
    CHECK(err.empty());
    CHECK(loaded.provider == "cpu");
    CHECK(loaded.aim_strength == doctest::Approx(defaults().aim_strength));
}

TEST_CASE("config: 旧 fov_radius_px 迁移到 roi_side_px（检测区域不变）") {
    TempJson tf("migrate_fov");
    struct Case {
        double fov;
        int roi;
    };
    // 旧 ROI 公式：align32(2*ceil(clamp(fov,40,480)) + 192)，与旧版 detect_region_side_for_fov 一致。
    const Case cases[] = {
        {40.0, 288},   {100.0, 416}, {170.0, 544}, {200.0, 608},
        {480.0, 1152}, {0.0, 288},   {9999.0, 1152},
    };
    for (const Case& cs : cases) {
        tf.write("{\"fov_radius_px\": " + std::to_string(cs.fov) + "}");
        config::AppConfig c;
        std::string err;
        REQUIRE(config::load_config(tf.str(), c, err));
        CHECK(err.empty());
        CHECK(c.roi_side_px == cs.roi);
    }

    // 迁移函数本身：非有限 fov 按旧默认 200 处理（ROI=608）。
    CHECK(apex::legacy_fov_to_roi_side(std::numeric_limits<double>::quiet_NaN()) == 608);
    CHECK(apex::legacy_fov_to_roi_side(std::numeric_limits<double>::infinity()) == 608);

    // 新键优先：两个键同时存在时忽略旧键。
    tf.write(R"({"roi_side_px": 100, "fov_radius_px": 480})");
    config::AppConfig both;
    std::string err;
    REQUIRE(config::load_config(tf.str(), both, err));
    CHECK(both.roi_side_px == 100);

    // 新键类型不符时回退到旧键迁移；旧键也非法时保留默认 608。
    tf.write(R"({"roi_side_px": "big", "fov_radius_px": 100})");
    config::AppConfig fallback;
    REQUIRE(config::load_config(tf.str(), fallback, err));
    CHECK(fallback.roi_side_px == 416);

    tf.write(R"({"roi_side_px": null, "fov_radius_px": "big"})");
    config::AppConfig none;
    REQUIRE(config::load_config(tf.str(), none, err));
    CHECK(none.roi_side_px == 608);

    // 允许非 32 对齐/非整数输入：四舍五入后按 [100,1152] 夹紧。
    tf.write(R"({"roi_side_px": 100})");
    config::AppConfig min_side;
    REQUIRE(config::load_config(tf.str(), min_side, err));
    CHECK(min_side.roi_side_px == 100);
    tf.write(R"({"roi_side_px": 416.6})");
    config::AppConfig rounded;
    REQUIRE(config::load_config(tf.str(), rounded, err));
    CHECK(rounded.roi_side_px == 417);
    // 极端大数/负数在取整前先夹紧，不溢出。
    tf.write(R"({"roi_side_px": 1e300})");
    config::AppConfig huge;
    REQUIRE(config::load_config(tf.str(), huge, err));
    CHECK(huge.roi_side_px == 1152);
    tf.write(R"({"roi_side_px": -1e300})");
    config::AppConfig tiny;
    REQUIRE(config::load_config(tf.str(), tiny, err));
    CHECK(tiny.roi_side_px == 100);
}

TEST_CASE("config: 保存到不存在的目录 -> false 且带错误信息") {
    TempJson tf("nodir");
    const std::filesystem::path missing_dir = tf.path.parent_path() / "apex_no_such_dir_xyz";
    const std::string path = (missing_dir / "config.json").string();

    std::string err;
    CHECK_FALSE(config::save_config(path, config::default_config(), err));
    CHECK_FALSE(err.empty());
}

TEST_CASE("config: config_path 位于 exe 旁") {
    const std::filesystem::path exe = std::filesystem::path(config::exe_dir());
    const std::filesystem::path cfg = std::filesystem::path(config::config_path());

    CHECK(exe.is_absolute());
    CHECK(cfg.is_absolute());
    CHECK(cfg.filename() == "config.json");
    CHECK(cfg.parent_path() == exe);
}

TEST_CASE("config: resolve_path 处理相对/绝对/空路径") {
    CHECK(config::resolve_path("C:/base", "").empty());
    CHECK(config::resolve_path("C:/base", "D:/abs/model.onnx") == "D:/abs/model.onnx");

    const std::filesystem::path rel =
        std::filesystem::path(config::resolve_path("C:/base", "cfg/autoexec.cfg"));
    CHECK_FALSE(std::filesystem::path("cfg/autoexec.cfg").is_absolute());
    CHECK(rel.is_absolute());
    CHECK(rel.filename() == "autoexec.cfg");
    CHECK(rel.parent_path().filename() == "cfg");
    CHECK(rel.parent_path().parent_path() == std::filesystem::path("C:/base"));
}
