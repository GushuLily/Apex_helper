// t2 抓屏模块单元测试：窗口名模糊匹配、客户区->桌面纹理坐标映射、BGRA 裁剪。
// 不依赖真实桌面/DXGI 会话：只测试纯函数与 Capture 未初始化时的安全行为。
// 注意：doctest 的 main 由 tests/test_config.cpp 提供，本文件不要再定义 DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN。
#include <doctest.h>

#include "capture.hpp"
#include "capture_feed.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::uint8_t kPad = 0xCD;

// 合成 BGRA 测试图：像素 (x,y) 的 B/G 字节编码全局序号 index = y*width + x（低位在前），
// R=0x80、A=0xFF。stride 可大于 width*4，多出的行尾填充为 kPad。
apex::Frame make_image(int width, int height, int stride) {
    apex::Frame f;
    f.width = width;
    f.height = height;
    f.pixels.assign(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height), kPad);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int index = y * width + x;
            std::uint8_t* p = f.pixels.data() +
                              static_cast<std::size_t>(y) * static_cast<std::size_t>(stride) +
                              static_cast<std::size_t>(x) * 4u;
            p[0] = static_cast<std::uint8_t>(index & 0xFF);
            p[1] = static_cast<std::uint8_t>((index >> 8) & 0xFF);
            p[2] = 0x80;
            p[3] = 0xFF;
        }
    }
    return f;
}

apex::CaptureRect rect(int left, int top, int right, int bottom) {
    return apex::CaptureRect{left, top, right, bottom};
}

// 断言 out 的像素 (x,y) 来自源图 (src_x, src_y)（源图宽度 source_width）。
void check_pixel(const apex::Frame& out, int x, int y, int source_width, int src_x, int src_y) {
    REQUIRE(out.width > 0);
    REQUIRE(out.height > 0);
    REQUIRE(x >= 0);
    REQUIRE(y >= 0);
    REQUIRE(x < out.width);
    REQUIRE(y < out.height);
    REQUIRE(out.pixels.size() ==
            static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height) * 4u);
    const int index = src_y * source_width + src_x;
    const std::uint8_t* p = out.pixels.data() +
                            (static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width) +
                             static_cast<std::size_t>(x)) *
                                4u;
    CHECK(static_cast<int>(p[0]) == (index & 0xFF));
    CHECK(static_cast<int>(p[1]) == ((index >> 8) & 0xFF));
    CHECK(static_cast<int>(p[2]) == 0x80);
    CHECK(static_cast<int>(p[3]) == 0xFF);
}

void fill_sentinel(apex::Frame& f) {
    f.pixels.assign(64, 0x5A);
    f.width = 4;
    f.height = 4;
}

void check_cleared(const apex::Frame& f) {
    CHECK(f.width == 0);
    CHECK(f.height == 0);
    CHECK(f.pixels.empty());
    CHECK(f.empty());
}

}  // namespace

// ---------------------------------------------------------------------------
// 窗口名模糊匹配
// ---------------------------------------------------------------------------

TEST_CASE("capture: window_name_matches_apex 标题或类名包含 apex，ASCII 不区分大小写") {
    using apex::window_name_matches_apex;

    CHECK(window_name_matches_apex(L"Apex Legends", L"UnityWndClass"));
    CHECK(window_name_matches_apex(L"APEX LEGENDS", L"UnityWndClass"));
    CHECK(window_name_matches_apex(L"Apex 英雄", L"UnityWndClass"));
    CHECK(window_name_matches_apex(L"apex", L""));
    CHECK(window_name_matches_apex(L"", L"ApexWindowClass"));
    CHECK(window_name_matches_apex(L"Some title", L"MyApexThing"));
    CHECK(window_name_matches_apex(L"xxapexxx", L""));

    CHECK_FALSE(window_name_matches_apex(L"", L""));
    CHECK_FALSE(window_name_matches_apex(L"Counter-Strike 2", L"Valve001"));
    CHECK_FALSE(window_name_matches_apex(L"Legend", L"UnityWndClass"));
    CHECK_FALSE(window_name_matches_apex(L"ape", L"x"));
    CHECK_FALSE(window_name_matches_apex(L"APE", L""));  // 缺 x 不匹配
    CHECK_FALSE(window_name_matches_apex(L"APX", L""));
}

// ---------------------------------------------------------------------------
// 客户区屏幕坐标 -> 显示器桌面纹理坐标
// ---------------------------------------------------------------------------

TEST_CASE("capture: CaptureRect 基本语义") {
    const apex::CaptureRect r = rect(10, 20, 110, 70);
    CHECK(r.width() == 100);
    CHECK(r.height() == 50);
    CHECK_FALSE(r.empty());

    const apex::CaptureRect def{};
    CHECK(def.width() == 0);
    CHECK(def.height() == 0);
    CHECK(def.empty());

    CHECK(rect(10, 20, 10, 70).empty());
    CHECK(rect(10, 20, 110, 20).empty());
    CHECK(rect(110, 20, 10, 70).empty());
}

TEST_CASE("capture: map_client_to_desktop 全屏/窗口化与中心检测区域") {
    // 全屏无边框：客户区覆盖整块屏幕。
    const apex::CaptureRect full =
        apex::map_client_to_desktop(rect(0, 0, 1920, 1080), 0, 0, 1920, 1080);
    CHECK(full.left == 0);
    CHECK(full.top == 0);
    CHECK(full.right == 1920);
    CHECK(full.bottom == 1080);
    CHECK(full.width() == 1920);
    CHECK(full.height() == 1080);

    // 窗口化：客户区原样映射到桌面纹理内的同一位置。
    const apex::CaptureRect windowed =
        apex::map_client_to_desktop(rect(300, 200, 1100, 800), 0, 0, 1920, 1080);
    CHECK(windowed.left == 300);
    CHECK(windowed.top == 200);
    CHECK(windowed.right == 1100);
    CHECK(windowed.bottom == 800);
    CHECK(windowed.width() == 800);
    CHECK(windowed.height() == 600);

    // ---- 准星区域检测：ROI 边长严格等于参数值（100 就是 100×100；不再用 2×FOV+192 公式）----
    using apex::center_region_for_roi;
    using apex::detect_region_side_for_roi;
    CHECK(detect_region_side_for_roi(100) == 100);
    CHECK(detect_region_side_for_roi(101) == 101);    // 非 32 对齐原样保留
    CHECK(detect_region_side_for_roi(416) == 416);
    CHECK(detect_region_side_for_roi(608) == 608);
    CHECK(detect_region_side_for_roi(1152) == 1152);
    CHECK(detect_region_side_for_roi(9999) == 1152);  // 超过上限夹到 1152
    CHECK(detect_region_side_for_roi(0) == 608);      // 非法/非正按默认 ROI
    CHECK(detect_region_side_for_roi(-10) == 608);

    // 2560x1440 + ROI=416 -> 区域 416x416，居中 (1072,512)，中心仍是客户区中心 (1280,720)。
    {
        const apex::CenterCrop c = center_region_for_roi(2560, 1440, 416);
        REQUIRE(c.valid());
        CHECK(c.width == 416);
        CHECK(c.height == 416);
        CHECK(c.left == 1072);
        CHECK(c.top == 512);
        CHECK(c.left + c.width / 2 == 1280);
        CHECK(c.top + c.height / 2 == 720);
    }
    // 1080p + ROI=100 -> 100x100，居中 (910,490)，中心仍是 (960,540)。
    {
        const apex::CenterCrop c = center_region_for_roi(1920, 1080, 100);
        REQUIRE(c.valid());
        CHECK(c.width == 100);
        CHECK(c.height == 100);
        CHECK(c.left == 910);
        CHECK(c.top == 490);
        CHECK(c.left + c.width / 2 == 960);
        CHECK(c.top + c.height / 2 == 540);
    }
    // 2048x1152 + ROI=416 -> 同边长 416，原点随客户区变为 (816,368)，中心 (1024,576)。
    {
        const apex::CenterCrop c = center_region_for_roi(2048, 1152, 416);
        REQUIRE(c.valid());
        CHECK(c.width == 416);
        CHECK(c.left == 816);
        CHECK(c.top == 368);
        CHECK(c.left + c.width / 2 == 1024);
        CHECK(c.top + c.height / 2 == 576);
    }
    // ROI 变化 -> 区域重建（边长/原点变化）。ROI=608 即旧默认 FOV=200 的检测区域。
    {
        const apex::CenterCrop c = center_region_for_roi(2560, 1440, 608);
        CHECK(c.width == 608);
        CHECK(c.left == 976);
        CHECK(c.top == 416);
        const apex::CenterCrop small = center_region_for_roi(2048, 1152, 608);
        CHECK(small.width == 608);
        CHECK(small.left == 720);
        CHECK(small.top == 272);
    }
    // ROI=1152（上限）：2048x1152 下占满客户区高度且水平居中。
    {
        const apex::CenterCrop c = center_region_for_roi(2048, 1152, 1152);
        CHECK(c.width == 1152);
        CHECK(c.left == 448);
        CHECK(c.top == 0);
        const apex::CenterCrop big = center_region_for_roi(2560, 1440, 1152);
        CHECK(big.width == 1152);
        CHECK(big.left == 704);
        CHECK(big.top == 144);
    }
    // 客户区小于 ROI（极小窗口化）：收缩到短边（不强制偶数/32 对齐），仍居中且不越界。
    {
        const apex::CenterCrop c = center_region_for_roi(1280, 720, 1152);
        REQUIRE(c.valid());
        CHECK(c.width == 720);
        CHECK(c.height == 720);
        CHECK(c.left == 280);
        CHECK(c.top == 0);
        CHECK(c.left >= 0);
        CHECK(c.top >= 0);
        CHECK(c.left + c.width <= 1280);
        CHECK(c.top + c.height <= 720);
        const apex::CenterCrop odd = center_region_for_roi(200, 100, 608);
        CHECK(odd.width == 100);
        CHECK(odd.height == 100);
        CHECK(odd.left == 50);
        CHECK(odd.top == 0);
        // 奇数客户区短边：允许奇数边长，中心偏差 <= 1px。
        const apex::CenterCrop odd_client = center_region_for_roi(201, 101, 608);
        REQUIRE(odd_client.valid());
        CHECK(odd_client.width == 101);
        CHECK(odd_client.height == 101);
        CHECK(odd_client.left >= 0);
        CHECK(odd_client.top >= 0);
        CHECK(std::abs(odd_client.left + odd_client.width / 2 - 201 / 2) <= 1);
    }
    // 非法客户区 -> 无效区域。
    CHECK_FALSE(center_region_for_roi(0, 1080, 608).valid());
    CHECK_FALSE(center_region_for_roi(1920, -1, 608).valid());

    // 全范围扫描：ROI 100..1152（含非 32 对齐）在常见 16:9 客户区与极小客户区下：
    //   实际边长 = min(ROI, 客户区短边)；区域不越界；派生有效吸附半径 <= 实际 ROI 半宽。
    for (const auto& sz : {std::pair{1920, 1080}, std::pair{2048, 1152}, std::pair{2560, 1440},
                           std::pair{1280, 720}, std::pair{200, 100}}) {
        for (int roi = 100; roi <= 1152; roi += 7) {
            const apex::CenterCrop c = center_region_for_roi(sz.first, sz.second, roi);
            REQUIRE(c.valid());
            const int expected = std::min(roi, std::min(sz.first, sz.second));
            CHECK(c.width == expected);
            CHECK(c.height == expected);
            CHECK(c.left >= 0);
            CHECK(c.top >= 0);
            CHECK(c.left + c.width <= sz.first);
            CHECK(c.top + c.height <= sz.second);
            CHECK(std::abs((c.left + c.width / 2) - sz.first / 2) <= 1);
            CHECK(std::abs((c.top + c.height / 2) - sz.second / 2) <= 1);
            const double radius = apex::roi_derived_aim_radius_px(expected);
            CHECK(radius <= static_cast<double>(expected) / 2.0);
            CHECK(radius >= 0.0);
            if (expected >= 100) CHECK(radius >= 40.0);
        }
    }

    // CaptureFeed：ROI 参数传递（钳制到 [100,1152]），供抓屏线程重建中心区域。
    {
        apex::CaptureFeed feed;
        CHECK(feed.roi_side_px() == 608);
        feed.set_roi_side_px(416);
        CHECK(feed.roi_side_px() == 416);
        feed.set_roi_side_px(9999);
        CHECK(feed.roi_side_px() == 1152);
        feed.set_roi_side_px(1);
        CHECK(feed.roi_side_px() == 100);
        feed.set_roi_side_px(0);
        CHECK(feed.roi_side_px() == 608);
        feed.set_roi_side_px(-5);
        CHECK(feed.roi_side_px() == 608);
    }
}

TEST_CASE("capture: map_client_to_desktop 副屏（右侧、左侧负坐标、上方）") {
    // 副屏在主屏右侧：桌面原点 (1920, 0)，2560x1440。
    const apex::CaptureRect right =
        apex::map_client_to_desktop(rect(2220, 100, 3020, 700), 1920, 0, 2560, 1440);
    CHECK(right.left == 300);
    CHECK(right.top == 100);
    CHECK(right.right == 1100);
    CHECK(right.bottom == 700);
    CHECK(right.width() == 800);
    CHECK(right.height() == 600);

    // 副屏在主屏左侧：桌面原点为负 (-1920, 0)。
    const apex::CaptureRect left =
        apex::map_client_to_desktop(rect(-1720, 100, -920, 700), -1920, 0, 1920, 1080);
    CHECK(left.left == 200);
    CHECK(left.top == 100);
    CHECK(left.right == 1000);
    CHECK(left.bottom == 700);

    // 副屏在主屏上方：原点 (0, -1080)。
    const apex::CaptureRect above =
        apex::map_client_to_desktop(rect(100, -900, 600, -200), 0, -1080, 1920, 1080);
    CHECK(above.left == 100);
    CHECK(above.top == 180);
    CHECK(above.right == 600);
    CHECK(above.bottom == 880);
}

TEST_CASE("capture: map_client_to_desktop 越界部分被夹紧到显示器可见区域") {
    // 窗口右下角超出显示器：只保留可见部分。
    const apex::CaptureRect bottom_right =
        apex::map_client_to_desktop(rect(1800, 900, 2200, 1200), 0, 0, 1920, 1080);
    CHECK(bottom_right.left == 1800);
    CHECK(bottom_right.top == 900);
    CHECK(bottom_right.right == 1920);
    CHECK(bottom_right.bottom == 1080);
    CHECK(bottom_right.width() == 120);
    CHECK(bottom_right.height() == 180);

    // 窗口左上角超出显示器（无边框窗口偏移或从负坐标起画）。
    const apex::CaptureRect top_left =
        apex::map_client_to_desktop(rect(-100, -50, 500, 300), 0, 0, 1920, 1080);
    CHECK(top_left.left == 0);
    CHECK(top_left.top == 0);
    CHECK(top_left.right == 500);
    CHECK(top_left.bottom == 300);

    // 窗口比显示器还大：整个显示器可见区域。
    const apex::CaptureRect bigger =
        apex::map_client_to_desktop(rect(-100, -100, 2020, 1180), 0, 0, 1920, 1080);
    CHECK(bigger.left == 0);
    CHECK(bigger.top == 0);
    CHECK(bigger.right == 1920);
    CHECK(bigger.bottom == 1080);
}

TEST_CASE("capture: map_client_to_desktop 无交集/空输入/非法尺寸返回空矩形") {
    // 完全在显示器之外。
    CHECK(apex::map_client_to_desktop(rect(1920, 0, 2400, 100), 0, 0, 1920, 1080).empty());
    CHECK(apex::map_client_to_desktop(rect(-500, 0, -10, 100), 0, 0, 1920, 1080).empty());
    CHECK(apex::map_client_to_desktop(rect(0, 1080, 100, 1200), 0, 0, 1920, 1080).empty());

    // 空客户区。
    CHECK(apex::map_client_to_desktop(rect(100, 100, 100, 200), 0, 0, 1920, 1080).empty());
    CHECK(apex::map_client_to_desktop(rect(100, 100, 200, 100), 0, 0, 1920, 1080).empty());

    // 非法桌面尺寸。
    CHECK(apex::map_client_to_desktop(rect(0, 0, 100, 100), 0, 0, 0, 1080).empty());
    CHECK(apex::map_client_to_desktop(rect(0, 0, 100, 100), 0, 0, 1920, 0).empty());
    CHECK(apex::map_client_to_desktop(rect(0, 0, 100, 100), 0, 0, -1920, -1080).empty());
}

// ---------------------------------------------------------------------------
// BGRA 裁剪
// ---------------------------------------------------------------------------

TEST_CASE("capture: crop_bgra 裁剪区域与像素一一对应，输出紧密排列") {
    constexpr int W = 8;
    constexpr int H = 6;
    const apex::Frame src = make_image(W, H, W * 4);

    // 先把 out 填成脏数据，验证成功路径会完整覆盖并调整尺寸。
    apex::Frame out;
    fill_sentinel(out);

    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(2, 1, 5, 4), out));
    CHECK(out.width == 3);
    CHECK(out.height == 3);
    CHECK(out.pixels.size() == 3u * 3u * 4u);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            check_pixel(out, x, y, W, 2 + x, 1 + y);
        }
    }

    // 整图裁剪：输出等于整幅源图。
    apex::Frame whole;
    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(0, 0, W, H), whole));
    CHECK(whole.width == W);
    CHECK(whole.height == H);
    CHECK(whole.pixels == src.pixels);
}

TEST_CASE("capture: crop_bgra 正确处理带行尾填充的源图行跨度") {
    constexpr int W = 5;
    constexpr int H = 4;
    constexpr int PAD = 12;
    constexpr int STRIDE = W * 4 + PAD;
    const apex::Frame src = make_image(W, H, STRIDE);
    REQUIRE(src.pixels.size() == static_cast<std::size_t>(STRIDE) * H);

    // 子区域裁剪：逐行取 width*4 字节，不能把源行尾的 kPad 带进输出。
    apex::Frame out;
    fill_sentinel(out);
    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, STRIDE, rect(1, 1, 4, 3), out));
    CHECK(out.width == 3);
    CHECK(out.height == 2);
    CHECK(out.pixels.size() == 3u * 2u * 4u);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
            check_pixel(out, x, y, W, 1 + x, 1 + y);
        }
    }
    for (std::uint8_t byte : out.pixels) {
        CHECK(byte != kPad);
    }

    // 整图裁剪：源 stride 有填充，但输出必须紧密排列（size == W*H*4）。
    apex::Frame whole;
    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, STRIDE, rect(0, 0, W, H), whole));
    CHECK(whole.width == W);
    CHECK(whole.height == H);
    CHECK(whole.pixels.size() == static_cast<std::size_t>(W) * H * 4u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            check_pixel(whole, x, y, W, x, y);
        }
    }
}

TEST_CASE("capture: crop_bgra 越界裁剪区域自动夹紧到源图范围") {
    constexpr int W = 8;
    constexpr int H = 6;
    const apex::Frame src = make_image(W, H, W * 4);

    // 左上越界。
    apex::Frame out;
    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(-2, -1, 3, 2), out));
    CHECK(out.width == 3);
    CHECK(out.height == 2);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
            check_pixel(out, x, y, W, x, y);
        }
    }

    // 右下越界。
    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(6, 4, 100, 100), out));
    CHECK(out.width == 2);
    CHECK(out.height == 2);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            check_pixel(out, x, y, W, 6 + x, 4 + y);
        }
    }

    // 区域完全覆盖源图：得到整幅图。
    REQUIRE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(-10, -10, 100, 100), out));
    CHECK(out.width == W);
    CHECK(out.height == H);
    CHECK(out.pixels == src.pixels);
}

TEST_CASE("capture: crop_bgra 空区域或非法参数返回 false 并清空输出") {
    constexpr int W = 8;
    constexpr int H = 6;
    const apex::Frame src = make_image(W, H, W * 4);

    // 与源图无交集的区域。
    apex::Frame out;
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(W, 0, W + 2, 5), out));
    check_cleared(out);

    // 空区域。
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(2, 1, 2, 4), out));
    check_cleared(out);
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), W, H, W * 4, rect(2, 1, 5, 1), out));
    check_cleared(out);

    // 源指针为空。
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(nullptr, W, H, W * 4, rect(0, 0, 2, 2), out));
    check_cleared(out);

    // 非法源尺寸。
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), 0, H, W * 4, rect(0, 0, 2, 2), out));
    check_cleared(out);
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), W, -1, W * 4, rect(0, 0, 2, 2), out));
    check_cleared(out);

    // 源行跨度不足以容纳一行像素。
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), W, H, W * 4 - 1, rect(0, 0, 2, 2), out));
    check_cleared(out);
    fill_sentinel(out);
    CHECK_FALSE(apex::crop_bgra(src.pixels.data(), W, H, 0, rect(0, 0, 2, 2), out));
    check_cleared(out);
}

// ---------------------------------------------------------------------------
// 映射 + 裁剪组合（模拟“桌面纹理 -> 窗口客户区帧”的完整路径）
// ---------------------------------------------------------------------------

TEST_CASE("capture: 显示器原点 (1000,500) 上的窗口客户区映射并裁剪出正确帧") {
    constexpr int DW = 100;  // 桌面纹理尺寸
    constexpr int DH = 80;
    const apex::Frame desktop = make_image(DW, DH, DW * 4);

    // 客户区位于虚拟桌面 (1030,520)-(1100,570)；桌面纹理原点在 (1000,500)。
    const apex::CaptureRect region =
        apex::map_client_to_desktop(rect(1030, 520, 1100, 570), 1000, 500, DW, DH);
    REQUIRE(region.left == 30);
    REQUIRE(region.top == 20);
    REQUIRE(region.right == 100);
    REQUIRE(region.bottom == 70);
    REQUIRE(region.width() == 70);
    REQUIRE(region.height() == 50);

    apex::Frame out;
    REQUIRE(apex::crop_bgra(desktop.pixels.data(), DW, DH, DW * 4, region, out));
    CHECK(out.width == 70);
    CHECK(out.height == 50);
    CHECK(out.pixels.size() == 70u * 50u * 4u);
    check_pixel(out, 0, 0, DW, 30, 20);
    check_pixel(out, 69, 0, DW, 99, 20);
    check_pixel(out, 0, 49, DW, 30, 69);
    check_pixel(out, 69, 49, DW, 99, 69);

    // 客户区右侧超出桌面：映射结果夹紧，裁剪出的帧只包含可见部分。
    const apex::CaptureRect clipped =
        apex::map_client_to_desktop(rect(1080, 540, 1130, 600), 1000, 500, DW, DH);
    REQUIRE(clipped.left == 80);
    REQUIRE(clipped.top == 40);
    REQUIRE(clipped.right == 100);
    REQUIRE(clipped.bottom == 80);
    apex::Frame clipped_frame;
    REQUIRE(apex::crop_bgra(desktop.pixels.data(), DW, DH, DW * 4, clipped, clipped_frame));
    CHECK(clipped_frame.width == 20);
    CHECK(clipped_frame.height == 40);
    check_pixel(clipped_frame, 0, 0, DW, 80, 40);
    check_pixel(clipped_frame, 19, 39, DW, 99, 79);
}

// ---------------------------------------------------------------------------
// 未初始化的 Capture 不应触碰任何设备，且可安全析构
// ---------------------------------------------------------------------------

TEST_CASE("capture: 未初始化实例 mode=None、acquire 返回 false 且不改动 out") {
    apex::Capture cap;
    CHECK_FALSE(cap.initialized());
    CHECK(cap.mode() == apex::Capture::Mode::None);
    CHECK_FALSE(cap.using_fallback());
    CHECK(cap.window() == nullptr);

    apex::Frame frame;
    frame.pixels.assign(140, 0x11);
    frame.width = 7;
    frame.height = 5;
    CHECK_FALSE(cap.acquire(frame));
    CHECK(frame.width == 7);
    CHECK(frame.height == 5);
    CHECK(frame.pixels.size() == 140u);
    CHECK(frame.pixels[0] == 0x11);

    cap.shutdown();  // 未初始化时 shutdown 也必须安全
    CHECK_FALSE(cap.initialized());
    CHECK(cap.mode() == apex::Capture::Mode::None);
    CHECK_FALSE(cap.acquire(frame));
    CHECK(frame.width == 7);
}
