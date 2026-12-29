#include <doctest.h>

#include "aim.hpp"
#include "config.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

apex::Detection make_box(float cx, float cy, float w = 40.0f, float h = 80.0f, float score = 0.9f) {
    apex::Detection d{};
    d.cx = cx;
    d.cy = cy;
    d.w = w;
    d.h = h;
    d.score = score;
    return d;
}

// 与 AppConfig 默认瞄准段一致：fov 200 / 强度 0.35 / 平滑 0.35 / 头部。
aim::AimParams default_params() {
    aim::AimParams p{};
    p.fov_radius_px = 200.0f;
    p.aim_strength = 0.35f;
    p.smoothing = 0.35f;
    p.prefer_head = true;
    return p;
}

float vec_len(float x, float y) { return std::sqrt(x * x + y * y); }

}  // namespace

TEST_CASE("aim: 磁性曲线——核心区满磁力、边缘衰减、FOV 外为 0") {
    constexpr float fov = 200.0f;
    constexpr float gamma = aim::kMagneticGamma;
    constexpr float core = aim::kMagneticCoreRatio;

    // 核心区（<= 0.25*FOV = 50）：磁性恒为 1。
    CHECK(aim::magnetic_factor(0.0f, fov) == doctest::Approx(1.0f));
    CHECK(aim::magnetic_factor(10.0f, fov) == doctest::Approx(1.0f));
    CHECK(aim::magnetic_factor(50.0f, fov) == doctest::Approx(1.0f));
    // 核心区外：((1 - x)/(1 - core))^gamma。
    const float m60 = aim::magnetic_factor(60.0f, fov);
    const float m100 = aim::magnetic_factor(100.0f, fov);
    const float m150 = aim::magnetic_factor(150.0f, fov);
    CHECK(m60 < 1.0f);
    CHECK(m60 > m100);
    CHECK(m100 > m150);
    CHECK(m150 > 0.0f);
    CHECK(m100 == doctest::Approx(std::pow((1.0f - 0.5f) / (1.0f - core), gamma)));
    CHECK(aim::magnetic_factor(199.0f, fov) > 0.0f);
    CHECK(aim::magnetic_factor(200.0f, fov) == doctest::Approx(0.0f));
    CHECK(aim::magnetic_factor(250.0f, fov) == doctest::Approx(0.0f));

    // 0..FOV 单调不增（核心区平台 + 之后严格衰减）。
    float previous = 1.0f;
    for (int d = 0; d <= 200; ++d) {
        const float m = aim::magnetic_factor(static_cast<float>(d), fov);
        CHECK(m <= previous + 1e-6f);
        previous = m;
    }

    // 参数含义：core 越大核心区越宽（100px 处磁性更强）；gamma 越大中段衰减越快。
    CHECK(aim::magnetic_factor(100.0f, fov, gamma, 0.5f) > aim::magnetic_factor(100.0f, fov, gamma, 0.0f));
    CHECK(aim::magnetic_factor(100.0f, fov, 3.0f, core) < aim::magnetic_factor(100.0f, fov, 1.0f, core));

    // 非法参数 / 非有限输入返回 0，不产生 NaN。
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(aim::magnetic_factor(nan, fov) == 0.0f);
    CHECK(aim::magnetic_factor(10.0f, 0.0f) == 0.0f);
    CHECK(aim::magnetic_factor(10.0f, -5.0f) == 0.0f);
    CHECK(aim::magnetic_factor(10.0f, fov, 0.0f) == 0.0f);
    CHECK(aim::magnetic_factor(10.0f, fov, -1.0f) == 0.0f);
    CHECK(aim::magnetic_factor(10.0f, fov, gamma, nan) == 0.0f);
}

TEST_CASE("aim: 目标选择为 FOV 内离准星最近的有效框（多类别按优先级过滤）") {
    constexpr float cross_x = 960.0f;
    constexpr float cross_y = 540.0f;
    const std::vector<apex::Detection> dets{
        make_box(cross_x + 150.0f, cross_y, 40.0f, 80.0f, 0.99f),        // [0] d=150
        make_box(cross_x + 30.0f, cross_y + 40.0f, 40.0f, 80.0f, 0.55f),  // [1] d=50（最近）
        make_box(cross_x + 220.0f, cross_y, 40.0f, 80.0f, 0.99f),        // [2] FOV 外
        make_box(cross_x + 30.0f, cross_y + 40.0f, 0.0f, 80.0f, 0.99f),   // [3] 无效框（w=0）
    };
    CHECK(aim::select_target(dets, cross_x, cross_y, 200.0f) == 1);
    CHECK(aim::select_target(dets, cross_x, cross_y, 0.0f) == -1);
    CHECK(aim::select_target(dets, cross_x, cross_y, std::numeric_limits<float>::quiet_NaN()) == -1);

    // 等距时取 score 高者。
    const std::vector<apex::Detection> tie{
        make_box(cross_x + 30.0f, cross_y, 40.0f, 80.0f, 0.60f),
        make_box(cross_x - 30.0f, cross_y, 40.0f, 80.0f, 0.90f),
    };
    CHECK(aim::select_target(tie, cross_x, cross_y, 200.0f) == 1);
    CHECK(aim::select_target(tie, cross_x, cross_y, 29.0f) == -1);

    const std::vector<apex::Detection> origin{
        make_box(10.0f, 0.0f, 10.0f, 10.0f, 0.8f),
        make_box(20.0f, 0.0f, 10.0f, 10.0f, 0.8f),
    };
    CHECK(aim::select_target(origin, 0.0f, 0.0f, 50.0f) == 0);
    CHECK(aim::select_target({}, 0.0f, 0.0f, 200.0f) == -1);
    CHECK(aim::select_target(origin, std::numeric_limits<float>::quiet_NaN(), 0.0f, 200.0f) == -1);

    // ---- 多类别/多检测 id（26s: 0=敌人 1=队友 2=倒地 3=装置）----
    CHECK(aim::parse_class_priority("0, 2") == std::vector<int>{0, 2});
    CHECK(aim::parse_class_priority(" 3 ; 1 , 0 ") == std::vector<int>({3, 1, 0}));
    CHECK(aim::parse_class_priority("0,foo,2,0") == std::vector<int>({0, 2}));
    CHECK(aim::parse_class_priority("").empty());
    CHECK(aim::parse_class_priority("NoDigits").empty());

    apex::Detection enemy = make_box(cross_x + 60.0f, cross_y, 40.0f, 80.0f, 0.70f);
    enemy.class_id = 0;
    apex::Detection mate = make_box(cross_x + 10.0f, cross_y, 40.0f, 80.0f, 0.95f);
    mate.class_id = 1;
    apex::Detection downed = make_box(cross_x + 30.0f, cross_y, 40.0f, 80.0f, 0.80f);
    downed.class_id = 2;
    apex::Detection device = make_box(cross_x + 20.0f, cross_y, 40.0f, 80.0f, 0.90f);
    device.class_id = 3;
    const std::vector<int> prio{0, 2};
    const std::vector<apex::Detection> mixed{mate, device, downed, enemy};
    {
        // 队友最近且分数最高，但固定 0,2：只选敌人(class0)。
        const auto enemies = aim::filter_by_class_priority(mixed, cross_x, cross_y, 200.0f, prio);
        REQUIRE(enemies.size() == 1);
        CHECK(enemies[0].class_id == 0);
        CHECK(enemies[0].cx == doctest::Approx(cross_x + 60.0f));
        CHECK(aim::select_target(enemies, cross_x, cross_y, 200.0f) == 0);
    }
    {
        // 无敌人 → 退到倒地；队友/装置仍不参与。
        const std::vector<apex::Detection> no_enemy{mate, device, downed};
        const auto downed_only =
            aim::filter_by_class_priority(no_enemy, cross_x, cross_y, 200.0f, prio);
        REQUIRE(downed_only.size() == 1);
        CHECK(downed_only[0].class_id == 2);
        CHECK(downed_only[0].cx == doctest::Approx(cross_x + 30.0f));
    }
    {
        // 只有队友/装置 → 空；敌人 FOV 外/无效不算在场 → 退到倒地；允许类别都无 → 空。
        CHECK(aim::filter_by_class_priority({mate, device}, cross_x, cross_y, 200.0f, prio).empty());
        apex::Detection enemy_far = make_box(cross_x + 260.0f, cross_y, 40.0f, 80.0f, 0.99f);
        enemy_far.class_id = 0;
        apex::Detection enemy_bad = make_box(cross_x + 5.0f, cross_y, 0.0f, 80.0f, 0.99f);
        enemy_bad.class_id = 0;
        const auto fallback = aim::filter_by_class_priority({enemy_far, enemy_bad, mate, downed},
                                                            cross_x, cross_y, 200.0f, prio);
        REQUIRE(fallback.size() == 1);
        CHECK(fallback[0].class_id == 2);
        CHECK(aim::filter_by_class_priority({enemy_far, enemy_bad, mate, device}, cross_x, cross_y,
                                            200.0f, prio)
                  .empty());
    }
    {
        // priority 为空 = 不筛类别（按原最近逻辑，最近的是队友）。
        const auto all = aim::filter_by_class_priority(mixed, cross_x, cross_y, 200.0f, {});
        CHECK(all.size() == 4);
        const int nearest = aim::select_target(all, cross_x, cross_y, 200.0f);
        REQUIRE(nearest >= 0);
        CHECK(all[static_cast<std::size_t>(nearest)].class_id == 1);
    }
}

TEST_CASE("aim: 骨骼优先——头/胸瞄点、按比例磁吸与目标信息") {
    // 框中心 (100,100)、40x100：框顶 y=50；头=50+15%=65，胸=50+38%=88。
    const apex::Detection box = make_box(100.0f, 100.0f, 40.0f, 100.0f, 0.9f);
    const aim::AimPoint head_pt = aim::bone_point(box, true);
    const aim::AimPoint chest_pt = aim::bone_point(box, false);
    CHECK(head_pt.x == doctest::Approx(100.0f));
    CHECK(chest_pt.x == doctest::Approx(100.0f));
    CHECK(head_pt.y == doctest::Approx(65.0f));
    CHECK(chest_pt.y == doctest::Approx(88.0f));
    CHECK(head_pt.y < chest_pt.y);
    CHECK(chest_pt.y < box.cy);
    CHECK(head_pt.y > box.cy - 0.5f * box.h);

    const std::vector<apex::Detection> dets{box};
    aim::AimParams p = default_params();
    p.aim_strength = 0.5f;
    p.smoothing = 1.0f;  // 直接看单帧比例磁吸
    p.prefer_head = true;

    aim::Aim head_aim(p);
    head_aim.set_trigger(true);
    const aim::AimOutput head_out = head_aim.update(dets, 0.0f, 0.0f);
    REQUIRE(head_out.target.valid);
    CHECK(head_out.target.head);
    CHECK(head_out.target.index == 0);
    CHECK(head_out.target.aim_point.x == doctest::Approx(100.0f));
    CHECK(head_out.target.aim_point.y == doctest::Approx(65.0f));
    // FOV 准入按框中心距离（141.42），磁性/吸力按准星->瞄点距离（119.27）。
    const float d_box = vec_len(100.0f, 100.0f);
    const float d_aim = vec_len(100.0f, 65.0f);
    const float mag = aim::magnetic_factor(d_aim, 200.0f);
    const float gain = 0.5f * mag;
    CHECK(head_out.target.box_distance == doctest::Approx(d_box));
    CHECK(head_out.target.aim_distance == doctest::Approx(d_aim));
    CHECK(head_out.target.magnetic == doctest::Approx(mag));
    CHECK(head_out.target.strength == doctest::Approx(d_aim * gain));  // 期望步长（比例控制）
    // 平滑=1、未触发限速：delta = 误差向量 × gain。
    CHECK(head_out.delta.dx == doctest::Approx(100.0f * gain));
    CHECK(head_out.delta.dy == doctest::Approx(65.0f * gain));
    CHECK(vec_len(head_out.delta.dx, head_out.delta.dy) <= aim::kMaxAngularSpeedPx + 1e-4f);

    p.prefer_head = false;
    aim::Aim chest_aim(p);
    chest_aim.set_trigger(true);
    const aim::AimOutput chest_out = chest_aim.update(dets, 0.0f, 0.0f);
    REQUIRE(chest_out.target.valid);
    CHECK_FALSE(chest_out.target.head);
    CHECK(chest_out.target.aim_point.x == doctest::Approx(100.0f));
    CHECK(chest_out.target.aim_point.y == doctest::Approx(88.0f));
    const float d_chest = vec_len(100.0f, 88.0f);
    const float gain_chest = 0.5f * aim::magnetic_factor(d_chest, 200.0f);
    CHECK(chest_out.target.box_distance == doctest::Approx(d_box));
    CHECK(chest_out.target.aim_distance == doctest::Approx(d_chest));
    CHECK(chest_out.target.strength == doctest::Approx(d_chest * gain_chest));
    CHECK(chest_out.delta.dx == doctest::Approx(100.0f * gain_chest));
    CHECK(chest_out.delta.dy == doctest::Approx(88.0f * gain_chest));

    // 无效框没有瞄点。
    const aim::AimPoint invalid = aim::bone_point(make_box(10.0f, 10.0f, 0.0f, 40.0f), true);
    CHECK(invalid.x == 0.0f);
    CHECK(invalid.y == 0.0f);
}

TEST_CASE("aim: AppConfig 瞄准段映射到 AimParams（仅 4 个行为参数）") {
    const config::AppConfig cfg = config::default_config();
    const aim::AimParams p = aim::params_from_config(cfg);
    // 默认 ROI 608 -> 派生吸附半径 208（margin 96）。
    CHECK(p.fov_radius_px == doctest::Approx(208.0f));
    CHECK(p.aim_strength == doctest::Approx(0.35f));
    CHECK(p.smoothing == doctest::Approx(0.35f));
    CHECK(p.prefer_head == true);

    config::AppConfig custom = config::default_config();
    custom.roi_side_px = 416;  // 416 -> margin min(96,69)=69，半径 208-69=139
    custom.aim_strength = 0.6;
    custom.smoothing = 0.2;
    custom.bone_preference = "chest";
    const aim::AimParams cp = aim::params_from_config(custom);
    CHECK(cp.fov_radius_px == doctest::Approx(139.0f));
    CHECK(cp.aim_strength == doctest::Approx(0.6f));
    CHECK(cp.smoothing == doctest::Approx(0.2f));
    CHECK(cp.prefer_head == false);

    // 非法 AimParams 清洗：NaN/负值不进入计算。
    aim::AimParams bad{};
    bad.fov_radius_px = -1.0f;
    bad.aim_strength = std::numeric_limits<float>::quiet_NaN();
    bad.smoothing = 2.0f;
    aim::Aim aim(bad);
    CHECK(aim.params().fov_radius_px == 0.0f);
    CHECK(aim.params().aim_strength == doctest::Approx(0.35f));
    CHECK(aim.params().smoothing == doctest::Approx(1.0f));
}

TEST_CASE("aim: FOV 外零输出、边界零吸力；中心死区停住") {
    aim::AimParams p = default_params();
    p.aim_strength = 0.5f;
    p.smoothing = 1.0f;
    aim::Aim a(p);
    a.set_trigger(true);

    // 框中心距离 250 > FOV 200：不选、零输出。
    const aim::AimOutput outside = a.update({make_box(250.0f, 0.0f, 20.0f, 40.0f)}, 0.0f, 0.0f);
    CHECK(outside.triggered);
    CHECK_FALSE(outside.target.valid);
    CHECK(outside.target.index == -1);
    CHECK(outside.delta.dx == 0.0f);
    CHECK(outside.delta.dy == 0.0f);

    // 框中心恰在 FOV 边界 200：可选中，但瞄点距离 200.49 > FOV → 磁性 0、无位移。
    const aim::AimOutput edge = a.update({make_box(200.0f, 0.0f, 20.0f, 40.0f)}, 0.0f, 0.0f);
    REQUIRE(edge.target.valid);
    CHECK(edge.target.box_distance == doctest::Approx(200.0f));
    CHECK(edge.target.magnetic == doctest::Approx(0.0f));
    CHECK(edge.target.strength == doctest::Approx(0.0f));
    CHECK(edge.delta.dx == 0.0f);
    CHECK(edge.delta.dy == 0.0f);

    // 刚刚进入 FOV 内侧：磁性很小但 >0，比例步长 >0。
    const aim::AimOutput inside = a.update({make_box(199.0f, 0.0f, 20.0f, 40.0f)}, 0.0f, 0.0f);
    REQUIRE(inside.target.valid);
    CHECK(inside.target.magnetic > 0.0f);
    CHECK(inside.target.strength > 0.0f);
    CHECK(inside.delta.dx > 0.0f);
    CHECK(std::isfinite(inside.delta.dy));

    // 死区：瞄点距准星 0.5px（<=0.75）→ 输出 0；离开死区 1.5px → 输出 0.5*1.5=0.75px。
    aim::Aim b(p);
    b.set_trigger(true);
    const apex::Detection near_box = make_box(0.0f, 0.0f, 10.0f, 10.0f, 0.9f);  // 头瞄点 (0,-3.5)
    const aim::AimOutput in_dead = b.update({near_box}, 0.0f, -3.0f);
    REQUIRE(in_dead.target.valid);
    CHECK(in_dead.target.aim_distance == doctest::Approx(0.5f));
    CHECK(in_dead.delta.dx == 0.0f);
    CHECK(in_dead.delta.dy == 0.0f);
    const aim::AimOutput out_dead = b.update({near_box}, 0.0f, -2.0f);
    REQUIRE(out_dead.target.valid);
    CHECK(out_dead.target.aim_distance == doctest::Approx(1.5f));
    CHECK(out_dead.target.magnetic == doctest::Approx(1.0f));
    CHECK(out_dead.target.strength == doctest::Approx(0.75f));
    CHECK(vec_len(out_dead.delta.dx, out_dead.delta.dy) == doctest::Approx(0.75f));
    CHECK(out_dead.delta.dy < 0.0f);  // 朝瞄点方向
}

TEST_CASE("aim: 比例磁吸 EMA 平滑、单帧限速与 dt 注入") {
    // 胸部瞄点 (40,-1.2)：d_aim≈40.018 ≤ 核心 50 → 磁性=1，gain = 吸附强度。
    const apex::Detection target = make_box(40.0f, 0.0f, 10.0f, 10.0f, 0.9f);
    const float d = vec_len(40.0f, -1.2f);

    // ---- aim_strength=0.5、smoothing=0.5：raw = d*0.5；第一帧 delta = 0.5*raw；第二帧 0.75*raw ----
    aim::AimParams p = default_params();
    p.prefer_head = false;
    p.aim_strength = 0.5f;
    p.smoothing = 0.5f;
    aim::Aim ema(p);
    ema.set_trigger(true);
    const float raw = d * 0.5f;
    const aim::AimOutput e1 = ema.update({target}, 0.0f, 0.0f);
    REQUIRE(e1.target.valid);
    CHECK(e1.target.magnetic == doctest::Approx(1.0f));
    CHECK(e1.target.strength == doctest::Approx(raw));
    CHECK(vec_len(e1.delta.dx, e1.delta.dy) == doctest::Approx(0.5f * raw));
    CHECK(e1.delta.dx == doctest::Approx(0.5f * raw * 40.0f / d));
    CHECK(e1.delta.dy == doctest::Approx(0.5f * raw * -1.2f / d));
    const aim::AimOutput e2 = ema.update({target}, 0.0f, 0.0f);
    CHECK(vec_len(e2.delta.dx, e2.delta.dy) == doctest::Approx(0.75f * raw));
    CHECK(vec_len(e2.delta.dx, e2.delta.dy) > vec_len(e1.delta.dx, e1.delta.dy));
    CHECK(vec_len(e2.delta.dx, e2.delta.dy) < d);

    // ---- 单帧限速：strength=1、目标 100px（磁性<1，raw≈54px）→ 输出被 40px/帧 截断 ----
    aim::AimParams p2 = default_params();
    p2.prefer_head = false;
    p2.aim_strength = 1.0f;
    p2.smoothing = 1.0f;
    aim::Aim limited(p2);
    limited.set_trigger(true);
    const apex::Detection far_target = make_box(100.0f, 0.0f, 10.0f, 10.0f, 0.9f);
    const float d_far = vec_len(100.0f, -1.2f);
    const float gain_far = aim::magnetic_factor(d_far, 200.0f);  // aim_strength=1
    const float raw_far = d_far * gain_far;
    REQUIRE(raw_far > aim::kMaxAngularSpeedPx);
    const aim::AimOutput l1 = limited.update({far_target}, 0.0f, 0.0f);
    REQUIRE(l1.target.valid);
    CHECK(l1.target.strength == doctest::Approx(raw_far));
    CHECK(vec_len(l1.delta.dx, l1.delta.dy) == doctest::Approx(aim::kMaxAngularSpeedPx));
    CHECK(l1.delta.dx * (-1.2f) == doctest::Approx(l1.delta.dy * 100.0f));  // 方向沿误差向量
    const aim::AimOutput l2 = limited.update({far_target}, 0.0f, 0.0f);
    CHECK(vec_len(l2.delta.dx, l2.delta.dy) == doctest::Approx(aim::kMaxAngularSpeedPx));
    CHECK(l2.delta.dx == doctest::Approx(l1.delta.dx));
    CHECK(l2.delta.dy == doctest::Approx(l1.delta.dy));

    // ---- dt 注入：strength=1、smoothing=0.5、误差 d；两帧一次调用 = 0.75*d；拆两次 = 相同 ----
    aim::AimParams p3 = default_params();
    p3.prefer_head = false;
    p3.aim_strength = 1.0f;
    p3.smoothing = 0.5f;
    aim::Aim two_frames(p3);
    two_frames.set_trigger(true);
    const aim::AimOutput t2 = two_frames.update({target}, 0.0f, 0.0f, 2.0f / 60.0f);
    CHECK(vec_len(t2.delta.dx, t2.delta.dy) == doctest::Approx(0.75f * d));
    aim::Aim one_by_one(p3);
    one_by_one.set_trigger(true);
    const aim::AimOutput s1 = one_by_one.update({target}, 0.0f, 0.0f, 1.0f / 60.0f);
    const aim::AimOutput s2 = one_by_one.update({target}, 0.0f, 0.0f, 1.0f / 60.0f);
    CHECK(vec_len(s1.delta.dx, s1.delta.dy) == doctest::Approx(0.5f * d));
    CHECK(s2.delta.dx == doctest::Approx(t2.delta.dx));
    CHECK(s2.delta.dy == doctest::Approx(t2.delta.dy));

    // ---- dt<=0 / NaN：输出为零、目标照常上报、不推进状态 ----
    for (const float bad_dt : {0.0f, -1.0f / 60.0f, std::numeric_limits<float>::quiet_NaN()}) {
        aim::Aim frozen(p3);
        frozen.set_trigger(true);
        const aim::AimOutput f0 = frozen.update({target}, 0.0f, 0.0f, bad_dt);
        CHECK(f0.target.valid);
        CHECK(f0.delta.dx == 0.0f);
        CHECK(f0.delta.dy == 0.0f);
        const aim::AimOutput f1 = frozen.update({target}, 0.0f, 0.0f);
        CHECK(vec_len(f1.delta.dx, f1.delta.dy) == doctest::Approx(0.5f * d));  // 仍是全新第一帧
    }
}

TEST_CASE("aim: 触发门控——按住才输出，松开复位") {
    const apex::Detection target = make_box(50.0f, 0.0f, 10.0f, 10.0f, 0.9f);
    const std::vector<apex::Detection> dets{target};
    const std::vector<apex::Detection> none;

    aim::AimParams p = default_params();
    p.smoothing = 0.5f;
    aim::Aim a(p);

    // 未按触发：即使有目标也零输出、无目标。
    CHECK_FALSE(a.trigger());
    const aim::AimOutput idle = a.update(dets, 0.0f, 0.0f);
    CHECK_FALSE(idle.triggered);
    CHECK_FALSE(idle.target.valid);
    CHECK(idle.delta.dx == 0.0f);
    CHECK(idle.delta.dy == 0.0f);

    // 按住：开始输出，有目标信息。
    a.set_trigger(true);
    CHECK(a.trigger());
    const aim::AimOutput first = a.update(dets, 0.0f, 0.0f);
    CHECK(first.triggered);
    REQUIRE(first.target.valid);
    CHECK(first.target.index == 0);
    CHECK(first.target.head);
    CHECK(vec_len(first.delta.dx, first.delta.dy) > 0.0f);

    // 持续按住：比例步长 + EMA 累积，第二/三帧幅值增大。
    const aim::AimOutput second = a.update(dets, 0.0f, 0.0f);
    CHECK(second.triggered);
    CHECK(vec_len(second.delta.dx, second.delta.dy) > vec_len(first.delta.dx, first.delta.dy));
    a.set_trigger(true);  // 按住期间重复 set_trigger(true) 不复位
    const aim::AimOutput third = a.update(dets, 0.0f, 0.0f);
    CHECK(vec_len(third.delta.dx, third.delta.dy) > vec_len(second.delta.dx, second.delta.dy));

    // 松开：立即复位；松开期间零输出、无目标。
    a.set_trigger(false);
    CHECK_FALSE(a.trigger());
    const aim::AimOutput released = a.update(dets, 0.0f, 0.0f);
    CHECK_FALSE(released.triggered);
    CHECK_FALSE(released.target.valid);
    CHECK(released.delta.dx == 0.0f);
    CHECK(released.delta.dy == 0.0f);

    // 再次按住：第一帧与第一次按住的第一帧一致（证明松开已复位平滑状态）。
    a.set_trigger(true);
    const aim::AimOutput again = a.update(dets, 0.0f, 0.0f);
    CHECK(again.delta.dx == doctest::Approx(first.delta.dx));
    CHECK(again.delta.dy == doctest::Approx(first.delta.dy));

    // 按住期间空输入：零输出、目标无效，并复位平滑状态。
    const aim::AimOutput empty = a.update(none, 0.0f, 0.0f);
    CHECK(empty.triggered);
    CHECK_FALSE(empty.target.valid);
    CHECK(empty.delta.dx == 0.0f);
    CHECK(empty.delta.dy == 0.0f);
    const aim::AimOutput reacquired = a.update(dets, 0.0f, 0.0f);
    REQUIRE(reacquired.target.valid);
    CHECK(reacquired.delta.dx == doctest::Approx(first.delta.dx));
    CHECK(reacquired.delta.dy == doctest::Approx(first.delta.dy));

    // 按住期间只有无效框：同样零输出并复位。
    const std::vector<apex::Detection> invalid{
        make_box(50.0f, 0.0f, 0.0f, 10.0f, 0.9f),
        make_box(std::numeric_limits<float>::quiet_NaN(), 0.0f, 10.0f, 10.0f, 0.9f),
    };
    const aim::AimOutput bad = a.update(invalid, 0.0f, 0.0f);
    CHECK(bad.triggered);
    CHECK_FALSE(bad.target.valid);
    CHECK(bad.delta.dx == 0.0f);
    CHECK(bad.delta.dy == 0.0f);

    // 按住期间目标全部移出 FOV：零输出。
    const aim::AimOutput gone = a.update({make_box(260.0f, 0.0f, 10.0f, 10.0f)}, 0.0f, 0.0f);
    CHECK(gone.triggered);
    CHECK_FALSE(gone.target.valid);
    CHECK(gone.delta.dx == 0.0f);
    CHECK(gone.delta.dy == 0.0f);
}

TEST_CASE("aim: 目标切换复位、候选滞回与逼近中心不打转") {
    // ---- A. 目标切换复位平滑；同一目标小幅移动保持连续 ----
    aim::AimParams p = default_params();
    p.prefer_head = false;
    p.aim_strength = 0.5f;
    p.smoothing = 0.5f;
    aim::Aim a(p);
    a.set_trigger(true);

    const float d_a = vec_len(50.0f, -1.2f);
    const float gain_a = 0.5f * aim::magnetic_factor(d_a, 200.0f);
    const float raw_a = d_a * gain_a;
    const aim::AimOutput a1 = a.update({make_box(50.0f, 0.0f, 10.0f, 10.0f)}, 0.0f, 0.0f);
    const aim::AimOutput a2 = a.update({make_box(50.0f, 0.0f, 10.0f, 10.0f)}, 0.0f, 0.0f);
    CHECK(vec_len(a1.delta.dx, a1.delta.dy) == doctest::Approx(0.5f * raw_a));
    CHECK(vec_len(a2.delta.dx, a2.delta.dy) == doctest::Approx(0.75f * raw_a));

    // 新目标在 -80（与上一目标无重叠）：切换并丢弃旧步长，第一帧 = 0.5*raw_b。
    const float d_b = vec_len(80.0f, -1.2f);
    const float gain_b = 0.5f * aim::magnetic_factor(d_b, 200.0f);
    const float raw_b = d_b * gain_b;
    const aim::AimOutput b1 = a.update({make_box(-80.0f, 0.0f, 10.0f, 10.0f)}, 0.0f, 0.0f);
    REQUIRE(b1.target.valid);
    CHECK(vec_len(b1.delta.dx, b1.delta.dy) == doctest::Approx(0.5f * raw_b));

    // 同一目标只移动 2px（IoU 足够高）：视为连续，EMA 步长保留。
    const float d_b2 = vec_len(78.0f, -1.2f);
    const float gain_b2 = 0.5f * aim::magnetic_factor(d_b2, 200.0f);
    const float raw_b2 = d_b2 * gain_b2;
    const aim::AimOutput b2 = a.update({make_box(-78.0f, 0.0f, 10.0f, 10.0f)}, 0.0f, 0.0f);
    CHECK(vec_len(b2.delta.dx, b2.delta.dy) == doctest::Approx(0.5f * raw_b2 + 0.25f * raw_b));

    // ---- B. 候选滞回：上一帧目标仍在场时，不因另一个候选变近而立刻跳目标 ----
    aim::Aim b(p);
    b.set_trigger(true);
    apex::Detection target_a = make_box(30.0f, 0.0f, 20.0f, 40.0f, 0.8f);
    apex::Detection target_b = make_box(60.0f, 0.0f, 20.0f, 40.0f, 0.9f);
    const aim::AimOutput keep1 = b.update({target_a, target_b}, 0.0f, 0.0f);
    REQUIRE(keep1.target.valid);
    CHECK(keep1.target.box.cx == doctest::Approx(30.0f));  // 最近的是 A
    target_b.cx = 5.0f;  // B 变得更近
    const aim::AimOutput keep2 = b.update({target_a, target_b}, 0.0f, 0.0f);
    REQUIRE(keep2.target.valid);
    CHECK(keep2.target.box.cx == doctest::Approx(30.0f));  // 滞回：仍保持 A，不跳变
    // A 消失后切到 B；目标切换复位平滑（第一帧 = 0.5*raw_b，而不是叠加 A 的步长）。
    const float d_b3 = vec_len(5.0f, ( -20.0f + 0.38f * 40.0f));  // 锚点 (5,-4.8)
    const float gain_b3 = 0.5f * aim::magnetic_factor(d_b3, 200.0f);
    const float raw_b3 = d_b3 * gain_b3;
    const aim::AimOutput switched = b.update({target_b}, 0.0f, 0.0f);
    REQUIRE(switched.target.valid);
    CHECK(switched.target.box.cx == doctest::Approx(5.0f));
    CHECK(vec_len(switched.delta.dx, switched.delta.dy) == doctest::Approx(0.5f * raw_b3));

    // ---- C. 闭环保龄：准星逐步逼近固定目标，距离单调不增、不越过、不绕圈，最终停在死区内 ----
    aim::AimParams m = default_params();
    m.fov_radius_px = 300.0f;
    m.aim_strength = 0.8f;
    m.smoothing = 0.6f;
    m.prefer_head = false;
    aim::Aim mag(m);
    mag.set_trigger(true);
    const apex::Detection enemy = make_box(300.0f, 200.0f, 60.0f, 120.0f, 0.9f);
    const aim::AimPoint aim_pt = aim::bone_point(enemy, false);  // (300, 185.6)
    float cross_x = 240.0f;
    float cross_y = 150.0f;
    float prev_d = vec_len(cross_x - aim_pt.x, cross_y - aim_pt.y);
    CHECK(prev_d > 10.0f);
    int zero_delta_frames = 0;
    for (int frame = 0; frame < 120; ++frame) {
        const float before_x = cross_x;
        const float before_y = cross_y;
        const float old_d = vec_len(before_x - aim_pt.x, before_y - aim_pt.y);
        const aim::AimOutput o = mag.update({enemy}, cross_x, cross_y, 1.0f / 60.0f);
        REQUIRE(o.target.valid);
        cross_x += o.delta.dx;
        cross_y += o.delta.dy;
        const float new_d = vec_len(cross_x - aim_pt.x, cross_y - aim_pt.y);
        CHECK(new_d <= old_d + 1e-3f);                    // 距离单调不增（不越过目标）
        CHECK(vec_len(o.delta.dx, o.delta.dy) <= old_d + 1e-3f);  // 单步不超过剩余距离
        if (o.delta.dx == 0.0f && o.delta.dy == 0.0f) ++zero_delta_frames;
        else CHECK(zero_delta_frames == 0);               // 停住后不应再次移动/绕圈
        prev_d = new_d;
    }
    CHECK(prev_d <= aim::kAimDeadzonePx + 1e-3f);  // 最终收敛到死区内
    CHECK(zero_delta_frames > 0);                   // 进入死区后输出为 0（停住，不来回绕）
}
