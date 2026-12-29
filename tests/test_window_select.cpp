// 游戏窗口选择 + 窗口模式判定 + 窗口化非零原点坐标链回归测试（纯逻辑，不依赖真实桌面）。
// 覆盖 H0：全屏 r5apex 进程窗口 vs 顶层 981x641 "Apex ..." 干扰窗口（旧版按标题子串 + Z 序会选错）。
// 覆盖 H1：981x641@(667,248)、ROI=443、model=416 下 模型坐标 -> 客户区坐标 -> 选靶 -> 输出位移。
#include <doctest.h>

#include "aim.hpp"
#include "capture.hpp"
#include "config.hpp"
#include "inference.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace {

apex::WindowCandidate make_candidate(const std::wstring& exe, const std::wstring& title,
                                     const std::wstring& cls, int left, int top, int width,
                                     int height, int z_order) {
    apex::WindowCandidate c;
    c.hwnd = static_cast<std::uintptr_t>(0x1000 + z_order);
    c.pid = 1000u + static_cast<unsigned long>(z_order);
    c.process_name = exe;
    c.title = title;
    c.class_name = cls;
    c.visible = true;
    c.top_level = true;
    c.z_order = z_order;
    c.win_left = left;
    c.win_top = top;
    c.win_right = left + width;
    c.win_bottom = top + height;
    c.client_left = left;
    c.client_top = top;
    c.client_width = width;
    c.client_height = height;
    c.style_popup = true;
    c.style_caption = false;
    return c;
}

// 1024x768 显示器上的 981x641 窗口化干扰窗口（位于 (667,248) 的测试是 1920x1080 场景）。
apex::WindowCandidate decoy_chrome(int z_order) {
    apex::WindowCandidate c = make_candidate(L"chrome.exe",
                                             L"Apex Legends - YouTube - Google Chrome",
                                             L"Chrome_WidgetWin_1", 667, 248, 981, 641, z_order);
    c.style_popup = false;
    c.style_caption = true;
    return c;
}

apex::WindowCandidate game_r5apex(int left, int top, int width, int height, int z_order) {
    apex::WindowCandidate c =
        make_candidate(L"r5apex.exe", L"Apex Legends", L"UnityWndClass", left, top, width, height,
                       z_order);
    c.covers_monitor = (left == 0 && top == 0 && width == 1920 && height == 1080);
    return c;
}

}  // namespace

// ===========================================================================
// 进程名 / 匹配分级
// ===========================================================================

TEST_CASE("window: 进程名匹配 r5apex.exe / DX12 分支，大小写与路径不敏感") {
    using apex::process_name_matches_apex;
    CHECK(process_name_matches_apex(L"r5apex.exe"));
    CHECK(process_name_matches_apex(L"R5APEX.EXE"));
    CHECK(process_name_matches_apex(L"r5apex_dx12.exe"));
    CHECK(process_name_matches_apex(L"R5APEX_DX11.EXE"));
    CHECK(process_name_matches_apex(L"C:\\Program Files\\Apex\\r5apex.exe"));
    CHECK(process_name_matches_apex(L"r5apex.exe "));  // 去首尾空白

    CHECK_FALSE(process_name_matches_apex(L""));
    CHECK_FALSE(process_name_matches_apex(L"chrome.exe"));
    CHECK_FALSE(process_name_matches_apex(L"powershell.exe"));
    CHECK_FALSE(process_name_matches_apex(L"r5apex_launcher.exe"));  // 启动器不是游戏主进程
    CHECK_FALSE(process_name_matches_apex(L"notr5apex.exe"));
    CHECK_FALSE(process_name_matches_apex(L"r5apex.exe.bak"));
    CHECK_FALSE(process_name_matches_apex(L"apex_helper.exe"));
}

TEST_CASE("window: match_apex_window 分级——进程名 > 精确标题/已知类 > 标题子串") {
    using apex::ApexWindowMatch;
    using apex::match_apex_window;

    apex::WindowCandidate game = game_r5apex(0, 0, 1920, 1080, 3);
    CHECK(match_apex_window(game) == ApexWindowMatch::GameProcess);

    // 进程名命中时，即使标题/类名完全没有 apex 也仍是最高优先级（全屏独占窗口标题可能为空）。
    apex::WindowCandidate bare = game;
    bare.title.clear();
    bare.class_name.clear();
    CHECK(match_apex_window(bare) == ApexWindowMatch::GameProcess);

    apex::WindowCandidate browser = decoy_chrome(0);
    CHECK(match_apex_window(browser) == ApexWindowMatch::TitleSubstring);

    apex::WindowCandidate exact = make_candidate(L"EA.exe", L"Apex Legends", L"EAAppWindow", 0, 0,
                                                 1600, 900, 0);
    CHECK(match_apex_window(exact) == ApexWindowMatch::ExactTitleOrGameClass);

    apex::WindowCandidate known_class = make_candidate(L"other.exe", L"Apex 英雄",
                                                       L"UnityWndClass", 0, 0, 1280, 720, 0);
    CHECK(match_apex_window(known_class) == ApexWindowMatch::ExactTitleOrGameClass);

    apex::WindowCandidate unrelated = make_candidate(L"cs2.exe", L"Counter-Strike 2", L"Valve001",
                                                     0, 0, 1920, 1080, 0);
    CHECK(match_apex_window(unrelated) == ApexWindowMatch::None);

    apex::WindowCandidate other_app = make_candidate(L"notepad.exe", L"notes.txt", L"Notepad", 0,
                                                     0, 800, 600, 0);
    CHECK(match_apex_window(other_app) == ApexWindowMatch::None);
}

// ===========================================================================
// 窗口选择（H0 回归）
// ===========================================================================

TEST_CASE("window: 全屏 r5apex 优先于顶层 981x641 的 'Apex ...' 浏览器窗口") {
    // 复现用户现场：真实游戏是全屏 r5apex（1920x1080@(0,0)），但 Z 序最上层是一个
    // 981x641@(667,248) 的浏览器窗口，标题含 "Apex Legends"（旧版会选中它 → 状态页显示窗口化）。
    std::vector<apex::WindowCandidate> candidates;
    candidates.push_back(decoy_chrome(0));               // Z 序最前（topmost）
    candidates.push_back(game_r5apex(0, 0, 1920, 1080, 1));
    const std::size_t idx = apex::select_apex_window_index(candidates);
    REQUIRE(idx == 1u);
    CHECK(apex::match_apex_window(candidates[idx]) == apex::ApexWindowMatch::GameProcess);
    CHECK(candidates[idx].covers_monitor);
    CHECK(apex::apex_window_better(candidates[1], candidates[0]));

    // 即使干扰窗口覆盖整个显示器且 Z 序更靠前，r5apex 进程仍然胜出。
    apex::WindowCandidate full_decoy = decoy_chrome(0);
    full_decoy.client_width = 1920;
    full_decoy.client_height = 1080;
    full_decoy.client_left = 0;
    full_decoy.client_top = 0;
    full_decoy.covers_monitor = true;
    candidates[0] = full_decoy;
    CHECK(apex::select_apex_window_index(candidates) == 1u);

    // 旧逻辑对照：仅按标题子串 + Z 序会选到 0（干扰窗口），正是用户机器上 client=981x641 的来源。
    CHECK(apex::window_name_matches_apex(candidates[0].title, candidates[0].class_name));
    CHECK(candidates[0].z_order < candidates[1].z_order);
}

TEST_CASE("window: 同名精确标题干扰窗口不能压过 r5apex") {
    // EA app / 启动器等窗口标题恰好就是 "Apex Legends"（分级 2），仍低于 r5apex 进程（分级 3）。
    std::vector<apex::WindowCandidate> candidates;
    candidates.push_back(make_candidate(L"EA.exe", L"Apex Legends", L"EAAppWindow", 0, 0, 1920,
                                        1080, 0));
    candidates[0].covers_monitor = true;
    candidates.push_back(game_r5apex(0, 0, 1920, 1080, 1));
    CHECK(apex::select_apex_window_index(candidates) == 1u);
}

TEST_CASE("window: 多个 r5apex 窗口选覆盖显示器/面积最大，最后按 Z 序") {
    std::vector<apex::WindowCandidate> candidates;
    candidates.push_back(game_r5apex(100, 100, 800, 600, 0));   // splash / 小窗口，Z 序最前
    candidates.push_back(game_r5apex(0, 0, 1920, 1080, 1));     // 主窗口，覆盖显示器
    CHECK(apex::select_apex_window_index(candidates) == 1u);

    // 同为非全屏：面积大的优先（启动器小窗 vs 游戏窗口化大窗）。
    std::vector<apex::WindowCandidate> both_windowed;
    both_windowed.push_back(game_r5apex(50, 50, 640, 480, 0));
    both_windowed.push_back(game_r5apex(50, 50, 1280, 720, 1));
    CHECK(apex::select_apex_window_index(both_windowed) == 1u);

    // 完全同级（同为 r5apex、面积相同、都非全屏）→ Z 序靠前。
    std::vector<apex::WindowCandidate> tie;
    tie.push_back(game_r5apex(50, 50, 1280, 720, 0));
    tie.push_back(game_r5apex(100, 100, 1280, 720, 1));
    CHECK(apex::select_apex_window_index(tie) == 0u);
}

TEST_CASE("window: 排除自身/工具窗口/owner 弹窗/最小化/空客户区/非顶层") {
    std::vector<apex::WindowCandidate> candidates;
    apex::WindowCandidate own = make_candidate(L"apex_helper.exe", L"Apex Helper",
                                               L"ApexHelperOverlayWindow", 26, 26, 500, 600, 0);
    own.own_process = true;
    candidates.push_back(own);

    apex::WindowCandidate tool = game_r5apex(0, 0, 1920, 1080, 1);
    tool.tool_window = true;
    candidates.push_back(tool);

    apex::WindowCandidate owned = game_r5apex(0, 0, 1920, 1080, 2);
    owned.owned = true;
    candidates.push_back(owned);

    apex::WindowCandidate minimized = game_r5apex(0, 0, 1920, 1080, 3);
    minimized.minimized = true;
    candidates.push_back(minimized);

    apex::WindowCandidate child = game_r5apex(0, 0, 1920, 1080, 4);
    child.top_level = false;
    candidates.push_back(child);

    apex::WindowCandidate empty = game_r5apex(0, 0, 0, 0, 5);
    candidates.push_back(empty);

    apex::WindowCandidate good = game_r5apex(50, 50, 1280, 720, 6);
    candidates.push_back(good);

    CHECK(apex::select_apex_window_index(candidates) == 6u);
}

TEST_CASE("window: 游戏进程存在但最小化/不可用时宁可不抓，也不回退到标题干扰窗口") {
    std::vector<apex::WindowCandidate> candidates;
    apex::WindowCandidate chrome = decoy_chrome(0);  // Z 序最前、可见
    candidates.push_back(chrome);
    apex::WindowCandidate minimized_game = game_r5apex(0, 0, 1920, 1080, 1);
    minimized_game.minimized = true;
    candidates.push_back(minimized_game);
    CHECK(apex::select_apex_window_index(candidates) == candidates.size());

    // 仅当场上完全没有 r5apex 候选时，才回退到标题匹配（兼容旧的测试窗口/非标准进程）。
    std::vector<apex::WindowCandidate> fallback_only;
    fallback_only.push_back(decoy_chrome(0));
    CHECK(apex::select_apex_window_index(fallback_only) == 0u);

    // helper 自己的窗口（"Apex Helper"）即使是唯一标题匹配也不能被选中。
    std::vector<apex::WindowCandidate> only_own;
    apex::WindowCandidate own = make_candidate(L"apex_helper.exe", L"Apex Helper",
                                               L"ApexHelperOverlayWindow", 26, 26, 500, 600, 0);
    own.own_process = true;
    only_own.push_back(own);
    CHECK(apex::select_apex_window_index(only_own) == only_own.size());
}

TEST_CASE("window: 无 r5apex 回退时 精确标题/已知类 > 子串；同级按全屏/面积/Z 序") {
    std::vector<apex::WindowCandidate> candidates;
    candidates.push_back(decoy_chrome(0));  // 子串，Z 序在前
    apex::WindowCandidate exact =
        make_candidate(L"EA.exe", L"Apex Legends", L"EAAppWindow", 0, 0, 1600, 900, 1);
    candidates.push_back(exact);
    CHECK(apex::select_apex_window_index(candidates) == 1u);

    // 两个都是子串候选：覆盖显示器的优先（即使 Z 序靠后/面积相同）。
    std::vector<apex::WindowCandidate> two_substrings;
    apex::WindowCandidate small = decoy_chrome(0);
    small.client_width = 1280;
    small.client_height = 720;
    two_substrings.push_back(small);
    apex::WindowCandidate big = decoy_chrome(1);
    big.client_left = 0;
    big.client_top = 0;
    big.client_width = 1920;
    big.client_height = 1080;
    big.covers_monitor = true;
    two_substrings.push_back(big);
    CHECK(apex::select_apex_window_index(two_substrings) == 1u);

    // 完全无匹配 / 空列表 → npos。
    apex::WindowCandidate other = make_candidate(L"notepad.exe", L"notes.txt", L"Notepad", 0, 0, 800,
                                                 600, 0);
    CHECK(apex::select_apex_window_index({other}) == 1u);
    CHECK(apex::select_apex_window_index({}) == 0u);
}

// ===========================================================================
// 窗口模式判定（H0.3）
// ===========================================================================

TEST_CASE("window: classify_window_mode 全屏/窗口化/无边框") {
    using apex::CaptureRect;
    using apex::WindowMode;
    using apex::classify_window_mode;
    using apex::window_mode_label;

    const CaptureRect monitor{0, 0, 1920, 1080};
    const CaptureRect full{0, 0, 1920, 1080};
    const CaptureRect windowed{667, 248, 1648, 889};  // 981x641，用户现场

    CHECK(classify_window_mode(full, monitor, true, false) == WindowMode::FullscreenBorderless);
    CHECK(classify_window_mode(full, monitor, false, false) ==
          WindowMode::FullscreenBorderless);  // 无 captions 即无边框
    CHECK(classify_window_mode(full, monitor, false, true) == WindowMode::Fullscreen);
    CHECK(classify_window_mode(windowed, monitor, true, false) == WindowMode::BorderlessWindow);
    CHECK(classify_window_mode(windowed, monitor, false, true) == WindowMode::Windowed);
    // 覆盖超出显示器也算覆盖（全屏窗口偶发 -8px 边框外扩）。
    CHECK(classify_window_mode(CaptureRect{-8, -8, 1928, 1088}, monitor, true, false) ==
          WindowMode::FullscreenBorderless);
    // 非法显示器矩形：无法判定覆盖，按无边框/窗口化处理。
    CHECK(classify_window_mode(full, CaptureRect{}, true, false) == WindowMode::BorderlessWindow);
    CHECK(classify_window_mode(full, CaptureRect{}, false, true) == WindowMode::Windowed);

    CHECK(std::string(window_mode_label(WindowMode::FullscreenBorderless)) ==
          "全屏（无边框，覆盖显示器）");
    CHECK(std::string(window_mode_label(WindowMode::Fullscreen)) == "全屏（覆盖显示器）");
    CHECK(std::string(window_mode_label(WindowMode::BorderlessWindow)) == "无边框窗口");
    CHECK(std::string(window_mode_label(WindowMode::Windowed)) == "窗口化");
}

// ===========================================================================
// H1：窗口化非零原点下的完整坐标链（981x641@(667,248) + ROI 443 + model 416）
// ===========================================================================

TEST_CASE("coords: 窗口化 981x641@(667,248) ROI=443 model=416 已知目标 → 检测/选靶/输出正确") {
    // ---- 1) 客户区 981x641 位于屏幕 (667,248)；ROI 443 居中：origin=(269,99) ----
    const int client_w = 981;
    const int client_h = 641;
    const int roi = 443;
    const int client_left = 667;
    const int client_top = 248;
    const apex::CenterCrop crop = apex::center_region_for_roi(client_w, client_h, roi);
    REQUIRE(crop.valid());
    CHECK(crop.width == 443);
    CHECK(crop.height == 443);
    CHECK(crop.left == 269);
    CHECK(crop.top == 99);

    // 区域在屏幕/桌面纹理中的位置（显示用，可为屏幕坐标）。
    const apex::CaptureRect region_screen{client_left + crop.left, client_top + crop.top,
                                          client_left + crop.left + crop.width,
                                          client_top + crop.top + crop.height};
    CHECK(region_screen.left == 936);
    CHECK(region_screen.top == 347);
    const apex::CaptureRect region =
        apex::map_client_to_desktop(region_screen, 0, 0, 1920, 1080);
    CHECK(region.left == 936);
    CHECK(region.top == 347);
    CHECK(region.width() == 443);
    // 抓屏元数据存的是「客户区相对原点」，不是屏幕绝对坐标：
    const int origin_x = region.left - (client_left - 0);
    const int origin_y = region.top - (client_top - 0);
    CHECK(origin_x == 269);
    CHECK(origin_y == 99);
    // 区域中心 = 客户区中心 = 准星（981/641 均为奇数，443 也为奇数，正好重合）。
    CHECK(origin_x + 443 / 2 == 490);  // 区域中心 x=490.5；准星 x=490.5
    CHECK(origin_y + 443 / 2 == 320);  // 区域中心 y=320.5；准星 y=320.5

    // ---- 2) 模型坐标 → 客户区坐标：已知目标在客户区 (600,400)（框 40x80）----
    const float target_client_x = 600.0f;
    const float target_client_y = 400.0f;
    const float box_w = 40.0f;
    const float box_h = 80.0f;
    // 模型输入 416：make_letterbox(443,443,416) -> scale=416/443，resized=416，pad=0。
    const apex::Letterbox lb = apex::make_letterbox(443, 443, 416);
    REQUIRE(lb.valid());
    CHECK(lb.resized_w == 416);
    CHECK(lb.resized_h == 416);
    CHECK(lb.pad_x == 0);
    CHECK(lb.pad_y == 0);
    const float s = 416.0f / 443.0f;
    // 模型坐标 = (客户区坐标 - ROI 原点) × 416/443；目标相对 ROI 原点为 (331,301)。
    const apex::Detection model_det{(target_client_x - origin_x) * s,
                                    (target_client_y - origin_y) * s, box_w * s, box_h * s, 0.9f,
                                    0};
    const apex::Detection screen = apex::model_to_client(model_det, lb, origin_x, origin_y);
    CHECK(screen.cx == doctest::Approx(target_client_x).epsilon(1e-4));
    CHECK(screen.cy == doctest::Approx(target_client_y).epsilon(1e-4));
    CHECK(screen.w == doctest::Approx(box_w).epsilon(1e-4));
    CHECK(screen.h == doctest::Approx(box_h).epsilon(1e-4));

    // 如果误把屏幕绝对原点 (936,347) 当客户区原点（旧基准混用假设），目标会被映射到
    // (1267,648)，距准星远超有效半径 → 选靶为空、输出为 0（这正是窗口化偏移的表现）。
    const apex::Detection wrong = apex::model_to_client(model_det, lb, region.left, region.top);
    CHECK(wrong.cx == doctest::Approx(target_client_x + client_left).epsilon(1e-4));
    CHECK(wrong.cy == doctest::Approx(target_client_y + client_top).epsilon(1e-4));

    // ---- 3) 选靶：准星 = 客户区中心 (490.5,320.5)，有效半径按 ROI 443 派生 = 148 ----
    const float crosshair_x = client_w * 0.5f;
    const float crosshair_y = client_h * 0.5f;
    const float radius = static_cast<float>(apex::roi_derived_aim_radius_px(roi));
    CHECK(radius == 148.0f);
    const std::vector<apex::Detection> all{screen};
    const auto candidates = aim::filter_by_class_priority(all, crosshair_x, crosshair_y, radius,
                                                          {0, 2});
    REQUIRE(candidates.size() == 1u);
    CHECK(aim::select_target(candidates, crosshair_x, crosshair_y, radius) == 0);
    // 目标框中心距准星 hypot(109.5,79.5)=135.3 <= 148，在 FOV 内。
    CHECK(std::hypot(screen.cx - crosshair_x, screen.cy - crosshair_y) ==
          doctest::Approx(135.31f).epsilon(0.01));

    // 错误基准下：目标被映射到 (1267,648)，距准星约 835px → FOV 外、无候选、无输出。
    const auto wrong_candidates =
        aim::filter_by_class_priority({wrong}, crosshair_x, crosshair_y, radius, {0, 2});
    CHECK(wrong_candidates.empty());

    // ---- 4) 输出：相对位移必须指向目标瞄点（胸/头），分量符号与比例正确 ----
    aim::AimParams params;
    params.fov_radius_px = radius;
    params.aim_strength = 1.0f;
    params.smoothing = 1.0f;
    params.prefer_head = false;  // 胸部：框顶向下 38%
    aim::Aim aim;
    aim.set_params(params);
    aim.set_trigger(true);
    const aim::AimOutput out = aim.update(candidates, crosshair_x, crosshair_y, 1.0f / 60.0f);
    REQUIRE(out.target.valid);
    CHECK(out.target.box.cx == doctest::Approx(target_client_x).epsilon(1e-4));
    CHECK(out.target.box.cy == doctest::Approx(target_client_y).epsilon(1e-4));
    const float chest_x = target_client_x;
    const float chest_y = (target_client_y - box_h * 0.5f) + 0.38f * box_h;  // 390.4
    CHECK(out.target.aim_point.x == doctest::Approx(chest_x).epsilon(1e-4));
    CHECK(out.target.aim_point.y == doctest::Approx(chest_y).epsilon(1e-4));
    CHECK(out.delta.dx > 0.0f);
    CHECK(out.delta.dy > 0.0f);
    // 方向 = (瞄点 - 准星)/距离：dx:dy = (600-490.5):(390.4-320.5) = 109.5:69.9
    CHECK(out.delta.dy / out.delta.dx ==
          doctest::Approx((chest_y - crosshair_y) / (chest_x - crosshair_x)).epsilon(1e-3));
    // 若误用了屏幕绝对基准，增量方向/大小都会变成另一个值（甚至无目标）：
    // 这里只断言正确基准下未越过瞄点且朝向目标。
    CHECK(out.delta.dx == doctest::Approx(7.22f).epsilon(0.02));
    CHECK(out.delta.dy == doctest::Approx(4.61f).epsilon(0.02));
}

TEST_CASE("coords: 全屏 1920x1080 原点 (0,0) 不回归（ROI 416 / model 416）") {
    const apex::CenterCrop crop = apex::center_region_for_roi(1920, 1080, 416);
    REQUIRE(crop.valid());
    CHECK(crop.left == 752);
    CHECK(crop.top == 332);
    CHECK(crop.width == 416);

    const apex::Letterbox lb = apex::make_letterbox(416, 416, 416);
    REQUIRE(lb.valid());
    CHECK(lb.scale == doctest::Approx(1.0f));
    // 目标位于准星右下方 (960+100, 540+50) = (1060,590)，框 40x80。
    // 全屏 ROI 原点 (752,332)、缩放 1：模型坐标 = 目标 - 原点 = (308,258)。
    const apex::Detection model{308.0f, 258.0f, 40.0f, 80.0f, 0.9f, 0};
    const apex::Detection screen = apex::model_to_client(model, lb, crop.left, crop.top);
    CHECK(screen.cx == doctest::Approx(1060.0f));
    CHECK(screen.cy == doctest::Approx(590.0f));
    const float radius = static_cast<float>(apex::roi_derived_aim_radius_px(416));
    CHECK(radius == 139.0f);
    const float cx = 960.0f;
    const float cy = 540.0f;
    const auto candidates = aim::filter_by_class_priority({screen}, cx, cy, radius, {0, 2});
    REQUIRE(candidates.size() == 1u);
    CHECK(aim::select_target(candidates, cx, cy, radius) == 0);
    aim::AimParams params;
    params.fov_radius_px = radius;
    params.aim_strength = 1.0f;
    params.smoothing = 1.0f;
    params.prefer_head = false;
    aim::Aim aim;
    aim.set_params(params);
    aim.set_trigger(true);
    const aim::AimOutput out = aim.update(candidates, cx, cy, 1.0f / 60.0f);
    REQUIRE(out.target.valid);
    CHECK(out.target.box.cx == doctest::Approx(1060.0f));
    CHECK(out.target.box.cy == doctest::Approx(590.0f));
    CHECK(out.delta.dx > 0.0f);
    CHECK(out.delta.dy > 0.0f);
    CHECK(out.delta.dy / out.delta.dx ==
          doctest::Approx((590.0f - 40.0f + 0.38f * 80.0f - cy) / (1060.0f - cx)).epsilon(1e-3));
}
