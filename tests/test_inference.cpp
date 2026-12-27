// 推理模块单元测试：
//   - nms_filter / letterbox / model_to_source 的纯函数行为
//   - Detector 生命周期与错误处理
//   - 真实默认模型 apex_v26m_416.onnx 的加载（运行时契约探测）与合成帧 predict
// 注意：测试 main 由 test_config.cpp 里的 DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN 提供。
#include <doctest.h>

#include "config.hpp"
#include "inference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include <windows.h>

namespace {

apex::Detection make_det(float cx, float cy, float w, float h, float score) {
    apex::Detection d;
    d.cx = cx;
    d.cy = cy;
    d.w = w;
    d.h = h;
    d.score = score;
    return d;
}

bool same_det(const apex::Detection& a, const apex::Detection& b) {
    return a.cx == b.cx && a.cy == b.cy && a.w == b.w && a.h == b.h && a.score == b.score;
}

// 从当前目录、可执行文件目录及其上溯目录中查找默认模型 apex_v26m_416.onnx
// （仓库根或构建输出目录 bin/ 下由 CMake post-build 复制）。
std::string find_default_model() {
    namespace fs = std::filesystem;
    std::vector<fs::path> bases;
    std::error_code ec;
    bases.push_back(fs::current_path(ec));

    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n > 0 && n < buf.size()) {
        fs::path dir = fs::path(buf.substr(0, n)).parent_path();
        for (int i = 0; i < 5 && !dir.empty(); ++i) {
            bases.push_back(dir);
            dir = dir.parent_path();
        }
    }

    for (const fs::path& base : bases) {
        const fs::path cand = base / "apex_v26m_416.onnx";
        if (fs::is_regular_file(cand, ec) && !ec) {
            const std::u8string u8 = cand.u8string();
            return std::string(u8.begin(), u8.end());
        }
    }
    return {};
}

// 合成一帧 BGRA：平滑渐变 + 确定性伪随机噪声（非空指针、非全零，避免退化输入）。
std::vector<std::uint8_t> make_frame(int width, int height, std::uint32_t seed) {
    std::vector<std::uint8_t> px(static_cast<std::size_t>(width) * height * 4U, 0);
    std::uint32_t state = seed;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            state = state * 1664525U + 1013904223U;
            const std::uint32_t noise = (state >> 24) & 0x1FU;
            const std::size_t i = (static_cast<std::size_t>(y) * width + x) * 4U;
            px[i + 0] = static_cast<std::uint8_t>(((x * 255) / (width > 1 ? width - 1 : 1)) / 2 +
                                                  noise);
            px[i + 1] = static_cast<std::uint8_t>(((y * 255) / (height > 1 ? height - 1 : 1)) / 2 +
                                                  noise);
            px[i + 2] = static_cast<std::uint8_t>(((x + y) * 255 / (width + height)) / 2 + noise);
            px[i + 3] = 255;
        }
    }
    return px;
}

void check_candidates_sane(const std::vector<apex::Detection>& dets) {
    for (const apex::Detection& d : dets) {
        CHECK(std::isfinite(d.cx));
        CHECK(std::isfinite(d.cy));
        CHECK(std::isfinite(d.w));
        CHECK(std::isfinite(d.h));
        CHECK(std::isfinite(d.score));
        CHECK(d.w > 0.0f);
        CHECK(d.h > 0.0f);
        CHECK(d.score > 0.0f);
    }
}

}  // namespace

// ===========================================================================
// nms_filter
// ===========================================================================

TEST_CASE("nms_filter: 空输入返回空") {
    const std::vector<apex::Detection> kept = apex::nms_filter({}, 0.45f);
    CHECK(kept.empty());
}

TEST_CASE("nms_filter: 不重叠框全部保留并按 score 降序") {
    const apex::Detection a = make_det(100.0f, 100.0f, 50.0f, 50.0f, 0.6f);
    const apex::Detection b = make_det(300.0f, 100.0f, 50.0f, 50.0f, 0.9f);
    const apex::Detection c = make_det(100.0f, 300.0f, 50.0f, 50.0f, 0.75f);
    const std::vector<apex::Detection> in{a, b, c};

    const std::vector<apex::Detection> kept = apex::nms_filter(in, 0.45f);
    REQUIRE(kept.size() == 3);
    CHECK(same_det(kept[0], b));
    CHECK(same_det(kept[1], c));
    CHECK(same_det(kept[2], a));

    // 入参不被修改（顺序与内容不变）。
    REQUIRE(in.size() == 3);
    CHECK(same_det(in[0], a));
    CHECK(same_det(in[1], b));
    CHECK(same_det(in[2], c));
}

TEST_CASE("nms_filter: 重叠框被高分框抑制，阈值边界为严格大于") {
    // IoU(A,B)：A(100,100,50,50)、B(110,100,50,50) -> 交集 40*50=2000，
    // 并集 2500+2500-2000=3000，IoU = 2/3 ≈ 0.6667。
    const apex::Detection a = make_det(100.0f, 100.0f, 50.0f, 50.0f, 0.9f);
    const apex::Detection b = make_det(110.0f, 100.0f, 50.0f, 50.0f, 0.8f);

    const std::vector<apex::Detection> kept = apex::nms_filter({b, a}, 0.45f);
    REQUIRE(kept.size() == 1);
    CHECK(same_det(kept[0], a));  // 即便低分框排在前面，仍保留高分框

    // 阈值为 0.7 时 0.6667 < 0.7，两个都保留。
    const std::vector<apex::Detection> kept_loose = apex::nms_filter({b, a}, 0.7f);
    REQUIRE(kept_loose.size() == 2);
    CHECK(same_det(kept_loose[0], a));
    CHECK(same_det(kept_loose[1], b));

    // 完全相同框 IoU = 1.0：阈值 1.0 时“严格大于”不成立，两个都保留。
    const apex::Detection dup = make_det(100.0f, 100.0f, 50.0f, 50.0f, 0.7f);
    const std::vector<apex::Detection> kept_equal = apex::nms_filter({a, dup}, 1.0f);
    REQUIRE(kept_equal.size() == 2);
    CHECK(same_det(kept_equal[0], a));
    CHECK(same_det(kept_equal[1], dup));

    // 阈值超过 1 按 1 处理；同样的两个框用 0.99 则抑制低分框。
    CHECK(apex::nms_filter({a, dup}, 5.0f).size() == 2);
    REQUIRE(apex::nms_filter({a, dup}, 0.99f).size() == 1);

    // 多类别：class_id 不同则即使框完全重叠也互不抑制（队友框不应压掉敌人框）；
    // 同类别仍按 IoU 抑制。
    apex::Detection a_class2 = a;
    a_class2.class_id = 2;
    const std::vector<apex::Detection> cross_class = apex::nms_filter({a, a_class2}, 0.45f);
    REQUIRE(cross_class.size() == 2);
    CHECK(cross_class[0].class_id == 0);
    CHECK(cross_class[1].class_id == 2);

    apex::Detection a2_same_class = a;
    a2_same_class.class_id = 2;
    a2_same_class.cx = 110.0f;
    a2_same_class.score = 0.8f;
    CHECK(apex::nms_filter({a_class2, a2_same_class}, 0.45f).size() == 1);

    // 端到端输出（26s [1,300,6]）不做整类 NMS，但实测低阈值下存在同目标重复框：
    // nms_for_output(end2end=true) 仅用更严格的 0.65 清理近重复框（此处 IoU=0.667 被清理）。
    const std::vector<apex::Detection> end2end_dup = apex::nms_for_output({b, a}, true, 0.45f);
    REQUIRE(end2end_dup.size() == 1);
    CHECK(same_det(end2end_dup[0], a));
    // IoU=0.5 的两个框：channels-first 的 0.45 NMS 抑制低分框；end2end 只清理 >=0.65 的重复框，
    // 两个框都保留（不会像整类二次 NMS 那样误删独立/部分重叠目标）。
    const apex::Detection c1 = make_det(100.0f, 100.0f, 60.0f, 60.0f, 0.9f);
    const apex::Detection c2 = make_det(120.0f, 100.0f, 60.0f, 60.0f, 0.8f);
    const std::vector<apex::Detection> end2end_overlap = apex::nms_for_output({c2, c1}, true, 0.45f);
    REQUIRE(end2end_overlap.size() == 2);
    CHECK(same_det(end2end_overlap[0], c1));
    CHECK(same_det(end2end_overlap[1], c2));
    const std::vector<apex::Detection> channels_out = apex::nms_for_output({b, a}, false, 0.45f);
    REQUIRE(channels_out.size() == 1);
    CHECK(same_det(channels_out[0], a));
    REQUIRE(apex::nms_for_output({c2, c1}, false, 0.45f).size() == 1);
}

TEST_CASE("nms_filter: 贪心 NMS 只与被保留框比较（链式重叠）") {
    // A(100,100,40,40,0.9) 与 B(120,100,40,40,0.8)：IoU = 800/3200 = 0.25。
    // B 与 C(140,100,40,40,0.7)：IoU = 0.25；A 与 C 不重叠（边界相接）。
    // 阈值 0.2：B 被 A 抑制；C 与 A 的 IoU = 0，不会被已抑制的 B 连带抑制。
    const apex::Detection a = make_det(100.0f, 100.0f, 40.0f, 40.0f, 0.9f);
    const apex::Detection b = make_det(120.0f, 100.0f, 40.0f, 40.0f, 0.8f);
    const apex::Detection c = make_det(140.0f, 100.0f, 40.0f, 40.0f, 0.7f);

    const std::vector<apex::Detection> kept = apex::nms_filter({c, b, a}, 0.2f);
    REQUIRE(kept.size() == 2);
    CHECK(same_det(kept[0], a));
    CHECK(same_det(kept[1], c));
}

TEST_CASE("nms_filter: 包含关系按交集/并集计算 IoU") {
    // 大框(100,100,100,100) 与小框(100,100,50,50)：IoU = 2500/10000 = 0.25。
    const apex::Detection big = make_det(100.0f, 100.0f, 100.0f, 100.0f, 0.9f);
    const apex::Detection small = make_det(100.0f, 100.0f, 50.0f, 50.0f, 0.8f);

    CHECK(apex::nms_filter({big, small}, 0.2f).size() == 1);       // 0.25 > 0.2 抑制
    CHECK(apex::nms_filter({big, small}, 0.25f).size() == 2);      // 0.25 不大于 0.25
    const std::vector<apex::Detection> kept = apex::nms_filter({small, big}, 0.2f);
    REQUIRE(kept.size() == 1);
    CHECK(same_det(kept[0], big));
}

TEST_CASE("nms_filter: 阈值夹紧与非法阈值") {
    const apex::Detection a = make_det(100.0f, 100.0f, 50.0f, 50.0f, 0.9f);
    const apex::Detection b = make_det(110.0f, 100.0f, 50.0f, 50.0f, 0.8f);

    // 负阈值按 0：任何正 IoU 都抑制。
    CHECK(apex::nms_filter({a, b}, -1.0f).size() == 1);
    // NaN 阈值按 0（不能变成“永不抑制”）。
    CHECK(apex::nms_filter({a, b}, std::numeric_limits<float>::quiet_NaN()).size() == 1);
    // 0 阈值下不重叠（IoU = 0）仍保留。
    CHECK(apex::nms_filter({a, make_det(300.0f, 300.0f, 10.0f, 10.0f, 0.1f)}, 0.0f).size() == 2);
}

TEST_CASE("nms_filter: 零面积框与同分框的稳定性") {
    // 零面积框不产生 IoU，不会抑制正常框。
    const apex::Detection flat = make_det(100.0f, 100.0f, 0.0f, 50.0f, 0.95f);
    const apex::Detection normal = make_det(100.0f, 100.0f, 50.0f, 50.0f, 0.8f);
    const std::vector<apex::Detection> kept = apex::nms_filter({flat, normal}, 0.0f);
    REQUIRE(kept.size() == 2);
    CHECK(same_det(kept[0], flat));
    CHECK(same_det(kept[1], normal));

    // 同分不重叠：保持输入相对顺序（stable）。
    const apex::Detection p = make_det(50.0f, 50.0f, 20.0f, 20.0f, 0.5f);
    const apex::Detection q = make_det(300.0f, 300.0f, 20.0f, 20.0f, 0.5f);
    const std::vector<apex::Detection> ties = apex::nms_filter({p, q}, 0.45f);
    REQUIRE(ties.size() == 2);
    CHECK(same_det(ties[0], p));
    CHECK(same_det(ties[1], q));

    // 同分重叠：先入参者胜出。
    const apex::Detection r = make_det(52.0f, 50.0f, 20.0f, 20.0f, 0.5f);
    const std::vector<apex::Detection> tie_overlap = apex::nms_filter({p, r}, 0.3f);
    REQUIRE(tie_overlap.size() == 1);
    CHECK(same_det(tie_overlap[0], p));
}

// ===========================================================================
// letterbox / model_to_source
// ===========================================================================

TEST_CASE("letterbox: 方形与常见分辨率") {
    const apex::Letterbox square = apex::make_letterbox(640, 640, 640);
    REQUIRE(square.valid());
    CHECK(square.resized_w == 640);
    CHECK(square.resized_h == 640);
    CHECK(square.pad_x == 0);
    CHECK(square.pad_y == 0);
    CHECK(square.scale == doctest::Approx(1.0f));

    const apex::Letterbox wide = apex::make_letterbox(1920, 1080, 640);
    REQUIRE(wide.valid());
    CHECK(wide.resized_w == 640);
    CHECK(wide.resized_h == 360);
    CHECK(wide.pad_x == 0);
    CHECK(wide.pad_y == 140);
    CHECK(wide.scale == doctest::Approx(1.0f / 3.0f));

    const apex::Letterbox portrait = apex::make_letterbox(720, 1280, 640);
    REQUIRE(portrait.valid());
    CHECK(portrait.resized_w == 360);
    CHECK(portrait.resized_h == 640);
    CHECK(portrait.pad_x == 140);
    CHECK(portrait.pad_y == 0);
    CHECK(portrait.scale == doctest::Approx(0.5f));

    const apex::Letterbox small = apex::make_letterbox(100, 50, 640);
    REQUIRE(small.valid());
    CHECK(small.resized_w == 640);
    CHECK(small.resized_h == 320);
    CHECK(small.pad_x == 0);
    CHECK(small.pad_y == 160);
    CHECK(small.scale == doctest::Approx(6.4f));
}

TEST_CASE("letterbox: 非法参数返回无效结果") {
    for (const apex::Letterbox& lb : {apex::make_letterbox(0, 100, 640),
                                      apex::make_letterbox(100, 0, 640),
                                      apex::make_letterbox(-10, 100, 640),
                                      apex::make_letterbox(100, 100, 0),
                                      apex::make_letterbox(100, 100, -1)}) {
        CHECK_FALSE(lb.valid());
        CHECK(lb.scale == 0.0f);
        CHECK(lb.model_size == 0);
    }
}

TEST_CASE("model_to_source: 模型坐标反算回原图坐标") {
    // 1920x1080 -> letterbox 后内容区 640x360，pad_y = 140，每轴缩放 1/3。
    const apex::Letterbox lb = apex::make_letterbox(1920, 1080, 640);
    // 原图中心 (960, 540) 对应模型坐标 (320, 540/3 + 140) = (320, 320)。
    const apex::Detection model = make_det(320.0f, 320.0f, 60.0f, 30.0f, 0.9f);
    const apex::Detection src = apex::model_to_source(model, lb);
    CHECK(src.cx == doctest::Approx(960.0f));
    CHECK(src.cy == doctest::Approx(540.0f));
    CHECK(src.w == doctest::Approx(180.0f));
    CHECK(src.h == doctest::Approx(90.0f));
    CHECK(src.score == doctest::Approx(0.9f));

    // Apex 两种客户区尺寸（16:9 整倍缩放，320 模型）：坐标必须按当前帧尺寸分别换算，
    // 2048x1152 与 2560x1440 之间切换后同一个模型框落到不同屏幕位置（区域变化不可复用旧坐标）。
    {
        const apex::Letterbox lb_small = apex::make_letterbox(2048, 1152, 320);
        const apex::Letterbox lb_big = apex::make_letterbox(2560, 1440, 320);
        REQUIRE(lb_small.valid());
        REQUIRE(lb_big.valid());
        // 2048x1152: scale=0.15625，内容 320x180，pad_y=70；模型中心 (160,160) -> (1024,576)。
        CHECK(lb_small.resized_w == 320);
        CHECK(lb_small.resized_h == 180);
        CHECK(lb_small.pad_x == 0);
        CHECK(lb_small.pad_y == 70);
        const apex::Detection small =
            apex::model_to_source(make_det(160.0f, 160.0f, 32.0f, 16.0f, 0.9f), lb_small);
        CHECK(small.cx == doctest::Approx(1024.0f));
        CHECK(small.cy == doctest::Approx(576.0f));
        CHECK(small.w == doctest::Approx(204.8f).epsilon(1e-4));
        CHECK(small.h == doctest::Approx(102.4f).epsilon(1e-4));
        // 2560x1440: scale=0.125，内容 320x180，pad_y=70；模型中心 (160,160) -> (1280,720)。
        CHECK(lb_big.resized_w == 320);
        CHECK(lb_big.resized_h == 180);
        CHECK(lb_big.pad_y == 70);
        const apex::Detection big =
            apex::model_to_source(make_det(160.0f, 160.0f, 32.0f, 16.0f, 0.9f), lb_big);
        CHECK(big.cx == doctest::Approx(1280.0f));
        CHECK(big.cy == doctest::Approx(720.0f));
        CHECK(big.w == doctest::Approx(256.0f));
        CHECK(big.h == doctest::Approx(128.0f));
        // 同一个模型坐标在两种区域下绝不相同；交叉使用旧区域会整体错位。
        CHECK(small.cx != doctest::Approx(big.cx));
        CHECK(small.cy != doctest::Approx(big.cy));
        // 非中心框：模型 (80, 115) 在 2048 帧 -> ((80-0)/0.15625, (115-70)/0.15625) = (512, 288)。
        const apex::Detection off =
            apex::model_to_source(make_det(80.0f, 115.0f, 16.0f, 16.0f, 0.9f), lb_small);
        CHECK(off.cx == doctest::Approx(512.0f));
        CHECK(off.cy == doctest::Approx(288.0f));
    }

    // 准星区域检测（中心裁切）的完整映射：模型 0..320 -> 区域像素 -> 客户区屏幕坐标。
    // 客户区 2560x1440、FOV=170 -> 区域边长 544，原点 (1008,448)：
    //   模型中心 (160,160) -> 区域中心 (272,272) -> 客户区中心 (1280,720)。
    //   模型 (80,115) -> 区域 (136,195.5) -> 屏幕 (1144, 643.5)。
    {
        const apex::Letterbox lb_region = apex::make_letterbox(544, 544, 320);
        REQUIRE(lb_region.valid());
        const apex::Detection center =
            apex::model_to_client(make_det(160.0f, 160.0f, 32.0f, 16.0f, 0.9f), lb_region, 1008, 448);
        CHECK(center.cx == doctest::Approx(1280.0f));
        CHECK(center.cy == doctest::Approx(720.0f));
        CHECK(center.w == doctest::Approx(54.4f).epsilon(1e-4));
        CHECK(center.h == doctest::Approx(27.2f).epsilon(1e-4));
        const apex::Detection off = apex::model_to_client(
            make_det(80.0f, 115.0f, 16.0f, 16.0f, 0.8f), lb_region, 1008, 448);
        CHECK(off.cx == doctest::Approx(1144.0f));
        CHECK(off.cy == doctest::Approx(643.5f));

        // 同一 FOV 在 2048x1152 客户区：区域仍 544，原点 (752,304)，中心随客户区中心变成 (1024,576)。
        const apex::Detection center_small =
            apex::model_to_client(make_det(160.0f, 160.0f, 32.0f, 16.0f, 0.9f), lb_region, 752, 304);
        CHECK(center_small.cx == doctest::Approx(1024.0f));
        CHECK(center_small.cy == doctest::Approx(576.0f));
        const apex::Detection off_small = apex::model_to_client(
            make_det(80.0f, 115.0f, 16.0f, 16.0f, 0.8f), lb_region, 752, 304);
        CHECK(off_small.cx == doctest::Approx(888.0f));
        CHECK(off_small.cy == doctest::Approx(499.5f));

        // FOV=200 -> 区域边长 608；2560x1440 原点 (976,416)；模型 (80,115) -> 区域 (152,218.5)
        // -> 屏幕 (1128, 634.5)。区域尺寸变化后比例也随之改变（608/320=1.9）。
        const apex::Letterbox lb_608 = apex::make_letterbox(608, 608, 320);
        const apex::Detection off_608 = apex::model_to_client(
            make_det(80.0f, 115.0f, 16.0f, 16.0f, 0.8f), lb_608, 976, 416);
        CHECK(off_608.cx == doctest::Approx(1128.0f));
        CHECK(off_608.cy == doctest::Approx(634.5f));
        const apex::Detection center_608 =
            apex::model_to_client(make_det(160.0f, 160.0f, 16.0f, 16.0f, 0.8f), lb_608, 976, 416);
        CHECK(center_608.cx == doctest::Approx(1280.0f));
        CHECK(center_608.cy == doctest::Approx(720.0f));
    }

    // 任意框往返一致（对 1366x768 这类缩放后需取整的尺寸也成立）。
    const apex::Letterbox lb2 = apex::make_letterbox(1366, 768, 640);
    REQUIRE(lb2.valid());
    const float sx = static_cast<float>(lb2.resized_w) / static_cast<float>(lb2.src_w);
    const float sy = static_cast<float>(lb2.resized_h) / static_cast<float>(lb2.src_h);
    const apex::Detection model2 =
        make_det(123.5f, 250.25f, 40.0f, 80.0f, 0.5f);
    // 先正向映射：source = (model - pad) / scale。
    const float src_cx = (model2.cx - static_cast<float>(lb2.pad_x)) / sx;
    const float src_cy = (model2.cy - static_cast<float>(lb2.pad_y)) / sy;
    const apex::Detection roundtrip = apex::model_to_source(model2, lb2);
    CHECK(roundtrip.cx == doctest::Approx(src_cx).epsilon(1e-5));
    CHECK(roundtrip.cy == doctest::Approx(src_cy).epsilon(1e-5));
    CHECK(roundtrip.w == doctest::Approx(model2.w / sx).epsilon(1e-5));
    CHECK(roundtrip.h == doctest::Approx(model2.h / sy).epsilon(1e-5));

    // 无效 letterbox：原样返回。
    const apex::Letterbox bad = apex::make_letterbox(0, 0, 640);
    const apex::Detection unchanged = apex::model_to_source(model, bad);
    CHECK(same_det(unchanged, model));
}

// ===========================================================================
// Detector 生命周期 / 错误处理
// ===========================================================================

TEST_CASE("Detector: 未初始化时的访问器与 predict 报错") {
    apex::Detector det;
    CHECK_FALSE(det.ready());
    CHECK(det.model_size() == 0);
    CHECK(det.provider().empty());
    CHECK(det.input_name().empty());
    CHECK(det.output_name().empty());
    CHECK(det.output_layout().empty());
    CHECK(det.fallback_reason().empty());

    std::vector<apex::Detection> out{make_det(1.0f, 2.0f, 3.0f, 4.0f, 0.5f)};
    std::string err;
    const std::uint8_t pixel[4] = {1, 2, 3, 255};
    CHECK_FALSE(det.predict(pixel, 1, 1, out, err));
    CHECK_FALSE(err.empty());
    CHECK(out.empty());

    det.shutdown();  // 可重复调用
    det.shutdown();
    CHECK_FALSE(det.ready());
}

TEST_CASE("Detector: 缺失模型 / 非法 provider_pref 导致 init 失败且 err 非空") {
    apex::Detector det;
    std::string err = "stale";

    const std::string missing =
        (std::filesystem::temp_directory_path() / "apex_test_no_such_model_xyz.onnx").string();
    CHECK_FALSE(det.init(missing, "auto", 0, false, err));
    CHECK_FALSE(err.empty());
    CHECK_FALSE(det.ready());
    CHECK(det.model_size() == 0);
    CHECK(det.provider().empty());

    err = "stale";
    CHECK_FALSE(det.init("", "cpu", 0, false, err));
    CHECK_FALSE(err.empty());
    CHECK_FALSE(det.ready());

    const std::string model = find_default_model();
    REQUIRE_FALSE(model.empty());
    err = "stale";
    CHECK_FALSE(det.init(model, "cuda", 0, false, err));
    CHECK_FALSE(err.empty());
    CHECK_FALSE(det.ready());
    CHECK(det.model_size() == 0);

    // 失败后 predict 仍应明确报错而不是崩溃。
    std::vector<apex::Detection> out;
    err.clear();
    const std::uint8_t pixel[4] = {1, 2, 3, 255};
    CHECK_FALSE(det.predict(pixel, 1, 1, out, err));
    CHECK_FALSE(err.empty());
}

// ===========================================================================
// 真实默认模型 apex_v26m_416.onnx（根目录 / exe 旁）
// ===========================================================================

TEST_CASE("Detector: 真实 apex_v26m_416.onnx 加载（auto，DML 优先/CPU 回退）与合成帧 predict") {
    const std::string model = find_default_model();
    if (model.empty()) FAIL("apex_v26m_416.onnx not found from cwd/exe dir/ancestors");

    apex::Detector det;
    std::string err = "stale";
    REQUIRE(det.init(model, "auto", 0, /*input_255=*/false, err));
    CHECK(err.empty());
    CHECK(det.ready());

    // 运行时探测到的模型契约（apex_v26m_416.onnx 实测：images [1,3,416,416] -> output0 [1,300,6]）。
    CHECK(det.model_size() > 0);
    CHECK(det.model_size() == 416);
    CHECK(det.input_name() == "images");
    CHECK(det.output_name() == "output0");
    const std::string prov = det.provider();
    const bool provider_known = (prov == "directml" || prov == "cpu");
    CHECK(provider_known);
    // YOLO26 one2one 端到端输出：已做 TopK，不再需要 NMS；行格式 [x1,y1,x2,y2,score,class_id]。
    CHECK(det.output_layout() == "end2end [1,300,6] (x1,y1,x2,y2,score,class)");
    CHECK(det.output_is_end2end());  // 端到端 TopK 输出：引擎不得再叠加 NMS
    // 26m 模型 metadata["names"] 实测为拼音：{0:'di', 1:'wo', 2:'daodi', 3:'fake'}（4 类）。
    const std::map<int, std::string> names = det.class_names();
    REQUIRE(names.size() == 4);
    CHECK(names.at(0) == "di");
    CHECK(names.at(1) == "wo");
    CHECK(names.at(2) == "daodi");
    CHECK(names.at(3) == "fake");
    CHECK(det.class_name(0) == "di");
    CHECK(det.class_name(2) == "daodi");
    CHECK(det.class_name(99).empty());
    if (det.provider() == "cpu") {
        // auto 模式落到 CPU 时一定记录了回退原因。
        CHECK_FALSE(det.fallback_reason().empty());
    } else {
        CHECK(det.fallback_reason().empty());
    }

    // 合成帧 1：与模型输入同尺寸 640x640。
    {
        const std::vector<std::uint8_t> frame = make_frame(640, 640, 0xA11CEu);
        std::vector<apex::Detection> out;
        err = "stale";
        REQUIRE(det.predict(frame.data(), 640, 640, out, err));
        CHECK(err.empty());
        check_candidates_sane(out);
        CHECK(det.output_layout() == "end2end [1,300,6] (x1,y1,x2,y2,score,class)");
    }

    // 合成帧 2：16:9 非方形帧，触发 letterbox 缩放 + 上下灰边。
    {
        const std::vector<std::uint8_t> frame = make_frame(1280, 720, 0xB0B0u);
        std::vector<apex::Detection> out;
        err = "stale";
        REQUIRE(det.predict(frame.data(), 1280, 720, out, err));
        CHECK(err.empty());
        check_candidates_sane(out);
    }

    // 合成帧 3：竖屏帧，触发左右灰边。
    {
        const std::vector<std::uint8_t> frame = make_frame(360, 640, 0xC0FFEEu);
        std::vector<apex::Detection> out;
        err = "stale";
        REQUIRE(det.predict(frame.data(), 360, 640, out, err));
        CHECK(err.empty());
        check_candidates_sane(out);
    }

    // 非法帧：在进入 ORT 之前被拒绝，out 被清空、err 非空、实例保持可用。
    {
        std::vector<apex::Detection> out{make_det(1.0f, 2.0f, 3.0f, 4.0f, 0.5f)};
        err.clear();
        CHECK_FALSE(det.predict(nullptr, 640, 640, out, err));
        CHECK_FALSE(err.empty());
        CHECK(out.empty());

        out.push_back(make_det(1.0f, 2.0f, 3.0f, 4.0f, 0.5f));
        err.clear();
        CHECK_FALSE(det.predict(nullptr, 0, 640, out, err));
        CHECK_FALSE(err.empty());
        CHECK(out.empty());

        const std::vector<std::uint8_t> frame = make_frame(64, 64, 0xD00Du);
        out.push_back(make_det(1.0f, 2.0f, 3.0f, 4.0f, 0.5f));
        err = "stale";
        REQUIRE(det.predict(frame.data(), 64, 64, out, err));
        CHECK(err.empty());
        check_candidates_sane(out);
    }

    // 可选：exe 旁若存在 26s 模型（apex_v26s_320.onnx），验证端到端输出契约、类别元数据与类别保留。
    // （该模型不入库；文件不存在时跳过，不影响默认 26m 模型主流程。）
    {
        const std::string v26 = config::resolve_path(config::exe_dir(), "apex_v26s_320.onnx");
        if (std::filesystem::exists(v26)) {
            apex::Detector d26;
            std::string e26;
            REQUIRE(d26.init(v26, "auto", 0, /*input_255=*/false, e26));
            CHECK(e26.empty());
            CHECK(d26.model_size() == 320);
            CHECK(d26.input_name() == "images");
            CHECK(d26.output_name() == "output0");
            // YOLO26 one2one 端到端输出：已做 TopK，不再需要 NMS；行格式 [x1,y1,x2,y2,score,class_id]。
            CHECK(d26.output_layout() == "end2end [1,300,6] (x1,y1,x2,y2,score,class)");
            CHECK(d26.output_is_end2end());  // 26s 端到端 TopK 输出：引擎不得再叠加 NMS
            const std::map<int, std::string> v26_names = d26.class_names();
            REQUIRE(v26_names.size() == 4);
            CHECK(v26_names.at(0) == "敌人");
            CHECK(v26_names.at(1) == "队友");
            CHECK(v26_names.at(2) == "倒地");
            CHECK(v26_names.at(3) == "装置");
            CHECK(d26.class_name(0) == "敌人");
            CHECK(d26.class_name(2) == "倒地");
            CHECK(d26.class_name(99).empty());

            const std::vector<std::uint8_t> f26 = make_frame(640, 360, 0x26u);
            std::vector<apex::Detection> o26;
            apex::PredictTimings pt26;
            e26 = "stale";
            REQUIRE(d26.predict(f26.data(), 640, 360, o26, e26, &pt26));
            CHECK(e26.empty());
            CHECK(pt26.preprocess_ms >= 0.0);
            CHECK(pt26.run_ms >= 0.0);
            CHECK(pt26.decode_ms >= 0.0);
            // 解码保留类别 id（0..3）且不丢框（TopK 固定 300 行）；分数/框几何合法。
            REQUIRE(o26.size() == 300);
            int seen_mask = 0;
            for (const apex::Detection& d : o26) {
                CHECK(d.class_id >= 0);
                CHECK(d.class_id <= 3);
                if (d.class_id >= 0 && d.class_id <= 3) seen_mask |= 1 << d.class_id;
                CHECK(std::isfinite(d.cx));
                CHECK(std::isfinite(d.cy));
                CHECK(std::isfinite(d.w));
                CHECK(std::isfinite(d.h));
                CHECK(std::isfinite(d.score));
                CHECK(d.score > 0.0f);
                CHECK(d.w > 0.0f);
                CHECK(d.h > 0.0f);
            }
            CHECK(seen_mask != 0);
        }
    }

    // shutdown 后可重新 init（重复初始化会先释放旧会话）。
    det.shutdown();
    CHECK_FALSE(det.ready());
    CHECK(det.model_size() == 0);
    CHECK(det.provider().empty());
    CHECK(det.input_name().empty());
    CHECK(det.output_name().empty());
}

TEST_CASE("Detector: 真实 apex_v26m_416.onnx 以 CPU provider + input_255=true 推理") {
    const std::string model = find_default_model();
    if (model.empty()) FAIL("apex_v26m_416.onnx not found from cwd/exe dir/ancestors");

    apex::Detector det;
    std::string err = "stale";
    REQUIRE(det.init(model, "cpu", 0, /*input_255=*/true, err));
    CHECK(err.empty());
    CHECK(det.ready());
    CHECK(det.provider() == "cpu");
    CHECK(det.fallback_reason().empty());  // 显式 cpu 不算回退
    CHECK(det.model_size() == 416);
    CHECK(det.input_name() == "images");
    CHECK(det.output_name() == "output0");

    const std::vector<std::uint8_t> frame = make_frame(800, 600, 0x5EEDu);
    std::vector<apex::Detection> out;
    err = "stale";
    REQUIRE(det.predict(frame.data(), 800, 600, out, err));
    CHECK(err.empty());
    check_candidates_sane(out);

    // 同一实例连续推理（复用输入缓冲/缩放表）结果保持一致。
    std::vector<apex::Detection> out_again;
    REQUIRE(det.predict(frame.data(), 800, 600, out_again, err));
    CHECK(err.empty());
    REQUIRE(out_again.size() == out.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        CHECK(out_again[i].cx == doctest::Approx(out[i].cx));
        CHECK(out_again[i].cy == doctest::Approx(out[i].cy));
        CHECK(out_again[i].w == doctest::Approx(out[i].w));
        CHECK(out_again[i].h == doctest::Approx(out[i].h));
        CHECK(out_again[i].score == doctest::Approx(out[i].score));
    }
}
