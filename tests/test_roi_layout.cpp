// ROI 单参数语义（边长=参数值）、派生吸附半径公式、旧 FOV 迁移公式，以及叠加层窗口
// 工作区适配（1080p@125%/150% 等）的纯逻辑测试。不依赖 Win32/D3D。
#include <doctest.h>

#include "types.hpp"
#include "ui_layout.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

TEST_CASE("roi: 吸附半径由 ROI 边长派生（margin=min(96,roi/6)，半径<=半宽）") {
    struct Case {
        int roi;
        int margin;
        int radius;
    };
    // 100 -> half 50, margin 16, 34 -> clamp 到下限 40；416 -> 208-69=139；608 -> 304-96=208；1152 -> 480。
    const Case cases[] = {
        {100, 16, 40},   {101, 16, 40},   {102, 17, 40},  {288, 48, 96},
        {416, 69, 139},  {575, 95, 192},  {576, 96, 192}, {608, 96, 208},
        {1152, 96, 480},
    };
    for (const Case& cs : cases) {
        CHECK(apex::roi_side_margin_px(cs.roi) == cs.margin);
        CHECK(apex::roi_derived_aim_radius_px(cs.roi) == doctest::Approx(cs.radius));
    }

    // 极小有效 ROI（客户区短边被压得很小）：半径下限让位于半宽，仍保证 <= ROI/2 且非负。
    CHECK(apex::roi_derived_aim_radius_px(80) == doctest::Approx(40.0));   // half 40, margin 13 -> 27 -> 40
    CHECK(apex::roi_derived_aim_radius_px(79) == doctest::Approx(39.0));   // half 39 -> 39
    CHECK(apex::roi_derived_aim_radius_px(68) == doctest::Approx(34.0));   // half 34, margin 11 -> 23 -> 34
    CHECK(apex::roi_derived_aim_radius_px(60) == doctest::Approx(30.0));   // half 30, margin 10 -> 20 -> 30
    CHECK(apex::roi_derived_aim_radius_px(2) == doctest::Approx(1.0));
    CHECK(apex::roi_derived_aim_radius_px(1) == doctest::Approx(0.0));
    CHECK(apex::roi_derived_aim_radius_px(0) == doctest::Approx(0.0));
    CHECK(apex::roi_derived_aim_radius_px(-10) == doctest::Approx(0.0));
    CHECK(apex::roi_side_margin_px(0) == 0);

    // 全范围：半径始终在 [min(40, roi/2), roi/2] 内；大 ROI 边距固定 96，小 ROI 边距 = roi/6。
    for (int roi = 100; roi <= 1152; ++roi) {
        const int half = roi / 2;
        const int margin = std::min(96, roi / 6);
        const double radius = apex::roi_derived_aim_radius_px(roi);
        CHECK(apex::roi_side_margin_px(roi) == margin);
        CHECK(radius <= static_cast<double>(half));
        CHECK(radius >= static_cast<double>(std::min(40, half)));
        const int expect_raw = half - margin;
        const int expect = std::clamp(expect_raw, std::min(40, half), half);
        CHECK(radius == doctest::Approx(static_cast<double>(expect)));
        if (roi >= 576) CHECK(margin == 96);
    }
}

TEST_CASE("roi: 旧 fov_radius_px -> 新 roi_side_px 迁移公式") {
    // 与旧版 detect_region_side_for_fov 完全一致：align32(2*ceil(clamp(fov,40,480)) + 192)。
    CHECK(apex::legacy_fov_to_roi_side(40.0) == 288);
    CHECK(apex::legacy_fov_to_roi_side(100.0) == 416);
    CHECK(apex::legacy_fov_to_roi_side(170.0) == 544);
    CHECK(apex::legacy_fov_to_roi_side(200.0) == 608);
    CHECK(apex::legacy_fov_to_roi_side(480.0) == 1152);
    CHECK(apex::legacy_fov_to_roi_side(0.0) == 288);     // 旧配置 clamp 规则：0 -> 40 -> 288
    CHECK(apex::legacy_fov_to_roi_side(-100.0) == 288);
    CHECK(apex::legacy_fov_to_roi_side(9999.0) == 1152);
    CHECK(apex::legacy_fov_to_roi_side(std::numeric_limits<double>::quiet_NaN()) == 608);
    CHECK(apex::legacy_fov_to_roi_side(std::numeric_limits<double>::infinity()) == 608);
    // 非整数 fov：ceil 后再算（旧行为）。
    CHECK(apex::legacy_fov_to_roi_side(100.2) == 416);  // 2*101+192=394 -> 416
    CHECK(apex::legacy_fov_to_roi_side(100.9) == 416);
    CHECK(apex::legacy_fov_to_roi_side(96.1) == 416);   // 2*97+192=386 -> 416
    CHECK(apex::legacy_fov_to_roi_side(96.0) == 384);   // 2*96+192=384

    // 保存时写出的旧键兼容镜像：旧版本按旧公式反算出的 ROI 与新 ROI 一致（32 对齐范围内）。
    CHECK(apex::legacy_fov_from_roi_side(416) == doctest::Approx(112.0));
    CHECK(apex::legacy_fov_from_roi_side(608) == doctest::Approx(208.0));
    CHECK(apex::legacy_fov_from_roi_side(1152) == doctest::Approx(480.0));
    CHECK(apex::legacy_fov_from_roi_side(288) == doctest::Approx(48.0));
    CHECK(apex::legacy_fov_from_roi_side(300) == doctest::Approx(54.0));
    CHECK(apex::legacy_fov_from_roi_side(100) == doctest::Approx(40.0));  // 旧版本无法表达 <288，夹到 40
    CHECK(apex::legacy_fov_from_roi_side(1152) <= apex::kAimFovMaxPx);
    for (int roi = 288; roi <= 1152; roi += 32) {
        const double fov = apex::legacy_fov_from_roi_side(roi);
        CHECK(apex::legacy_fov_to_roi_side(fov) == roi);
    }
}

TEST_CASE("ui_layout: 1080p 等工作区下窗口等比收缩") {
    using ui_layout::fit_to_work_area;

    // 1920x1080 @150%（工作区 1920x1040）：750x900 放得下，不收缩。
    const auto f150 = fit_to_work_area(1.5f, 500, 600, 1920, 1040);
    CHECK(f150.scale == doctest::Approx(1.5f));
    CHECK(f150.width == 750);
    CHECK(f150.height == 900);
    CHECK_FALSE(f150.shrunk);

    // 1920x1080 @200%（工作区 1920x1040）：1000x1200 超高，按高度收缩到 1040；宽高比保持。
    const auto f200 = fit_to_work_area(2.0f, 500, 600, 1920, 1040);
    REQUIRE(f200.shrunk);
    CHECK(f200.height == 1040);
    CHECK(f200.width <= 1920);
    CHECK(f200.width == static_cast<int>(std::lround(500.0 * (1040.0 / 600.0))));
    CHECK(f200.scale == doctest::Approx(1040.0 / 600.0));

    // 1366x768 @125%（工作区 1366x728）：625x750 超高，收缩到 728 高。
    const auto f1366 = fit_to_work_area(1.25f, 500, 600, 1366, 728);
    REQUIRE(f1366.shrunk);
    CHECK(f1366.height == 728);
    CHECK(f1366.width == static_cast<int>(std::lround(500.0 * (728.0 / 600.0))));
    CHECK(f1366.width <= 1366);

    // 1366x768 @100%：500x600 放得下。
    const auto f100 = fit_to_work_area(1.0f, 500, 600, 1366, 728);
    CHECK_FALSE(f100.shrunk);
    CHECK(f100.width == 500);
    CHECK(f100.height == 600);

    // 极小工作区（800x600）@150%：宽度也不够时取更小的宽/高比例（800/500=1.6, 600/600=1.0 -> 1.0）。
    const auto fsmall = fit_to_work_area(1.5f, 500, 600, 800, 600);
    REQUIRE(fsmall.shrunk);
    CHECK(fsmall.width == 500);
    CHECK(fsmall.height == 600);
    CHECK(fsmall.scale == doctest::Approx(1.0f));

    // 工作区非法（未知）：不做限制，仅按期望倍率。
    const auto funknown = fit_to_work_area(1.5f, 500, 600, 0, 0);
    CHECK_FALSE(funknown.shrunk);
    CHECK(funknown.width == 750);
    CHECK(funknown.height == 900);

    // 非法期望倍率回退 1.0。
    const auto finvalid = fit_to_work_area(std::numeric_limits<float>::quiet_NaN(), 500, 600, 1920, 1040);
    CHECK(finvalid.width == 500);
    CHECK(finvalid.height == 600);
    CHECK_FALSE(finvalid.shrunk);

    // 非 16:9 工作区 + 大倍率：结果永不超出工作区。
    const auto fwide = fit_to_work_area(3.0f, 500, 600, 1024, 768);
    CHECK(fwide.shrunk);
    CHECK(fwide.width <= 1024);
    CHECK(fwide.height <= 768);
    CHECK(fwide.height == 768);
}

TEST_CASE("ui_layout: 窗口位置 clamp 回工作区（含负坐标副屏）") {
    using ui_layout::place_in_work_area;
    using ui_layout::Rect;

    const Rect primary{0, 0, 1920, 1040};
    // 左上出屏 -> 贴左上。
    {
        const auto p = place_in_work_area(-100, -50, 750, 900, primary);
        CHECK(p.x == 0);
        CHECK(p.y == 0);
        CHECK(p.width == 750);
        CHECK(p.height == 900);
    }
    // 右下出屏 -> 贴右下（窗口完整可见）。
    {
        const auto p = place_in_work_area(2000, 900, 750, 900, primary);
        CHECK(p.x == 1920 - 750);
        CHECK(p.y == 1040 - 900);
    }
    // 已完全在工作区内：位置不变。
    {
        const auto p = place_in_work_area(100, 100, 750, 900, primary);
        CHECK(p.x == 100);
        CHECK(p.y == 100);
    }
    // 窗口比工作区还大（理论上已被 fit 收缩，这里兜底）：贴工作区左上角。
    {
        const auto p = place_in_work_area(50, 50, 2500, 1200, primary);
        CHECK(p.x == 0);
        CHECK(p.y == 0);
    }
    // 左侧负坐标副屏（-1920..0）：左右边界都按负坐标夹紧。
    {
        const Rect left_monitor{-1920, 0, 0, 1080};
        const auto p1 = place_in_work_area(-2000, 100, 750, 900, left_monitor);
        CHECK(p1.x == -1920);
        CHECK(p1.y == 100);
        const auto p2 = place_in_work_area(100, 100, 750, 900, left_monitor);
        CHECK(p2.x == -750);
    }
    // 工作区非法：原样返回。
    {
        const auto p = place_in_work_area(123, 456, 750, 900, Rect{});
        CHECK(p.x == 123);
        CHECK(p.y == 456);
        CHECK(p.width == 750);
        CHECK(p.height == 900);
    }
}
