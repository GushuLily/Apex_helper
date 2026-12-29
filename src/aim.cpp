#include "aim.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace aim {
namespace {

constexpr float kReferenceFps = 60.0f;      // 标准帧语义：1 帧 = 1/60 s
constexpr float kMaxFrameMultiplier = 4.0f; // 单次调用最多推进 4 个标准帧
constexpr float kSameTargetMinIou = 0.2f;   // 与上一帧目标 IoU 低于该值视为目标切换（滞回阈值）

bool is_finite(float v) noexcept { return std::isfinite(v); }

bool valid_box(const apex::Detection& box) noexcept {
    return is_finite(box.cx) && is_finite(box.cy) && is_finite(box.w) && is_finite(box.h) &&
           box.w > 0.0f && box.h > 0.0f;
}

bool in_fov(const apex::Detection& box, float crosshair_x, float crosshair_y,
            float fov_radius_px) noexcept {
    if (!valid_box(box) || !is_finite(crosshair_x) || !is_finite(crosshair_y) ||
        !is_finite(fov_radius_px) || !(fov_radius_px > 0.0f)) {
        return false;
    }
    const float dx = box.cx - crosshair_x;
    const float dy = box.cy - crosshair_y;
    return dx * dx + dy * dy <= fov_radius_px * fov_radius_px;
}

float box_iou(const apex::Detection& a, const apex::Detection& b) noexcept {
    if (!valid_box(a) || !valid_box(b)) return 0.0f;
    const float a_left = a.cx - 0.5f * a.w;
    const float a_right = a.cx + 0.5f * a.w;
    const float a_top = a.cy - 0.5f * a.h;
    const float a_bottom = a.cy + 0.5f * a.h;
    const float b_left = b.cx - 0.5f * b.w;
    const float b_right = b.cx + 0.5f * b.w;
    const float b_top = b.cy - 0.5f * b.h;
    const float b_bottom = b.cy + 0.5f * b.h;
    const float inter_w = std::max(0.0f, std::min(a_right, b_right) - std::max(a_left, b_left));
    const float inter_h = std::max(0.0f, std::min(a_bottom, b_bottom) - std::max(a_top, b_top));
    const float inter = inter_w * inter_h;
    const float area_a = a.w * a.h;
    const float area_b = b.w * b.h;
    const float uni = area_a + area_b - inter;
    if (!(uni > 0.0f) || !is_finite(uni)) return 0.0f;
    const float iou = inter / uni;
    return is_finite(iou) ? iou : 0.0f;
}

// 把调用方传入的参数清洗到安全范围，避免 NaN/负值进入每帧计算。
AimParams sanitize_params(const AimParams& in) noexcept {
    AimParams p = in;
    const AimParams defaults{};
    if (!is_finite(p.fov_radius_px) || p.fov_radius_px < 0.0f) p.fov_radius_px = 0.0f;
    if (!is_finite(p.aim_strength)) p.aim_strength = defaults.aim_strength;
    p.aim_strength = std::clamp(p.aim_strength, 0.0f, 1.0f);
    if (!is_finite(p.smoothing)) p.smoothing = defaults.smoothing;
    p.smoothing = std::clamp(p.smoothing, 0.0f, 1.0f);
    return p;
}

}  // namespace

AimParams params_from_config(const config::AppConfig& cfg) noexcept {
    AimParams p{};
    // 吸附半径由 ROI 边长派生（不再是独立配置项）。engine 会用「实际抓取 ROI」重新派生覆盖，
    // 这里给出按配置 ROI 派生的基准值（用于离线/测试/无帧场景）。
    p.fov_radius_px = static_cast<float>(apex::roi_derived_aim_radius_px(cfg.roi_side_px));
    p.aim_strength = static_cast<float>(cfg.aim_strength);
    p.smoothing = static_cast<float>(cfg.smoothing);
    p.prefer_head = cfg.bone_preference != "chest";
    return sanitize_params(p);
}

float magnetic_factor(float distance_px,
                      float fov_radius_px,
                      float gamma,
                      float core_ratio) noexcept {
    if (!is_finite(distance_px) || !is_finite(fov_radius_px) || !is_finite(gamma) ||
        !is_finite(core_ratio)) {
        return 0.0f;
    }
    if (!(fov_radius_px > 0.0f) || !(gamma > 0.0f) || distance_px < 0.0f) return 0.0f;
    const float core = std::clamp(core_ratio, 0.0f, 0.95f);
    const float x = distance_px / fov_radius_px;
    if (!(x < 1.0f)) return 0.0f;   // FOV 边界及以外：不吸
    if (x <= core) return 1.0f;     // 核心区：满磁力（gain 达到最大值）
    const float t = std::clamp((1.0f - x) / (1.0f - core), 0.0f, 1.0f);
    const float v = std::pow(t, gamma);
    return is_finite(v) ? v : 0.0f;
}

AimPoint bone_point(const apex::Detection& box, bool head) noexcept {
    AimPoint p{};
    if (!valid_box(box)) return p;
    constexpr float kHeadAnchorRatio = 0.15f;   // 框顶向下 15%：头部估算
    constexpr float kChestAnchorRatio = 0.38f;  // 框顶向下 38%：胸部估算
    const float top = box.cy - 0.5f * box.h;
    p.x = box.cx;
    p.y = top + (head ? kHeadAnchorRatio : kChestAnchorRatio) * box.h;
    return p;
}

int select_target(const std::vector<apex::Detection>& detections,
                  float crosshair_x,
                  float crosshair_y,
                  float fov_radius_px) noexcept {
    if (!is_finite(crosshair_x) || !is_finite(crosshair_y) || !is_finite(fov_radius_px) ||
        !(fov_radius_px > 0.0f)) {
        return -1;
    }
    const float radius_sq = fov_radius_px * fov_radius_px;
    if (!is_finite(radius_sq)) return -1;

    int best = -1;
    float best_dist_sq = std::numeric_limits<float>::infinity();
    float best_score = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < detections.size(); ++i) {
        const apex::Detection& d = detections[i];
        if (!valid_box(d)) continue;
        const float dx = d.cx - crosshair_x;
        const float dy = d.cy - crosshair_y;
        const float dist_sq = dx * dx + dy * dy;
        if (!(dist_sq <= radius_sq)) continue;  // FOV 外（NaN 也在此被排除）
        const float score = is_finite(d.score) ? d.score : 0.0f;
        const bool closer = dist_sq < best_dist_sq;
        const bool tie_higher_score = (dist_sq == best_dist_sq) && (score > best_score);
        if (best < 0 || closer || tie_higher_score) {
            best = static_cast<int>(i);
            best_dist_sq = dist_sq;
            best_score = score;
        }
    }
    return best;
}

std::vector<int> parse_class_priority(std::string_view text) {
    std::vector<int> out;
    long long cur = -1;
    bool have_digits = false;
    auto flush = [&]() {
        if (!have_digits) return;
        const int id = static_cast<int>(std::min<long long>(cur, 1000000));
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
        cur = -1;
        have_digits = false;
    };
    for (const char c : text) {
        if (c >= '0' && c <= '9') {
            if (!have_digits) {
                cur = 0;
                have_digits = true;
            }
            cur = std::min<long long>(cur * 10 + (c - '0'), 1000001);
        } else {
            flush();
        }
    }
    flush();
    return out;
}

std::vector<apex::Detection> filter_by_class_priority(const std::vector<apex::Detection>& detections,
                                                      float crosshair_x,
                                                      float crosshair_y,
                                                      float fov_radius_px,
                                                      const std::vector<int>& class_priority) {
    std::vector<apex::Detection> out;
    if (!is_finite(crosshair_x) || !is_finite(crosshair_y) || !is_finite(fov_radius_px) ||
        !(fov_radius_px > 0.0f)) {
        return out;
    }
    const float radius_sq = fov_radius_px * fov_radius_px;
    if (!is_finite(radius_sq)) return out;
    auto eligible = [&](const apex::Detection& d) {
        if (!valid_box(d)) return false;
        const float dx = d.cx - crosshair_x;
        const float dy = d.cy - crosshair_y;
        return dx * dx + dy * dy <= radius_sq;
    };
    if (class_priority.empty()) {
        // 未配置类别过滤：不筛类别，只剔除无效框与 FOV 外框。
        for (const apex::Detection& d : detections) {
            if (eligible(d)) out.push_back(d);
        }
        return out;
    }
    for (const int id : class_priority) {
        bool any = false;
        for (const apex::Detection& d : detections) {
            if (d.class_id == id && eligible(d)) {
                any = true;
                break;
            }
        }
        if (!any) continue;
        for (const apex::Detection& d : detections) {
            if (d.class_id == id && eligible(d)) out.push_back(d);
        }
        return out;  // 只返回最高优先级且在场类别的候选；不同类别不混选
    }
    return out;  // 允许类别均不在场：无候选（队友/装置等不选）
}

void Aim::set_params(const AimParams& params) noexcept {
    params_ = sanitize_params(params);
}

void Aim::reset() noexcept {
    target_index_ = -1;
    last_box_ = apex::Detection{};
    smooth_step_ = 0.0f;
}

void Aim::set_trigger(bool down) noexcept {
    if (!down) {
        reset();
        trigger_ = false;
        return;
    }
    if (!trigger_) reset();  // 松开 -> 按住：开始一次新的按持
    trigger_ = true;
}

AimOutput Aim::update(const std::vector<apex::Detection>& detections,
                      float crosshair_x,
                      float crosshair_y,
                      float dt_seconds) noexcept {
    AimOutput out{};
    out.triggered = trigger_;
    if (!trigger_) {
        reset();
        return out;
    }

    // ---- 1) 目标选择：FOV 内离准星最近；带时间滞回，保持上一帧目标避免两候选间跳变 ----
    const int nearest = select_target(detections, crosshair_x, crosshair_y, params_.fov_radius_px);
    if (nearest < 0) {
        reset();  // 无目标 / 空输入：复位平滑状态
        return out;
    }
    int index = nearest;
    if (target_index_ >= 0) {
        int keep = -1;
        float best_iou = kSameTargetMinIou;
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const apex::Detection& d = detections[i];
            if (!in_fov(d, crosshair_x, crosshair_y, params_.fov_radius_px)) continue;
            if (d.class_id != last_box_.class_id) continue;  // 不跨类别保持
            const float iou = box_iou(d, last_box_);
            if (iou >= best_iou) {
                best_iou = iou;
                keep = static_cast<int>(i);
            }
        }
        if (keep >= 0) index = keep;
    }

    const apex::Detection& box = detections[static_cast<std::size_t>(index)];
    const bool head = params_.prefer_head;
    const AimPoint anchor = bone_point(box, head);
    const float box_distance = std::hypot(box.cx - crosshair_x, box.cy - crosshair_y);
    const float aim_dx = anchor.x - crosshair_x;
    const float aim_dy = anchor.y - crosshair_y;
    const float aim_distance = std::hypot(aim_dx, aim_dy);

    const bool target_switched = (target_index_ < 0) || (index != target_index_) ||
                                 (box.class_id != last_box_.class_id) ||
                                 (box_iou(box, last_box_) < kSameTargetMinIou);
    if (target_switched) smooth_step_ = 0.0f;  // 目标切换：丢弃上一目标的步长状态
    target_index_ = index;
    last_box_ = box;

    // 磁性系数：核心区满磁力、边缘衰减、FOV 外 0；增益 = 吸附强度 × 磁性系数（每帧消除剩余误差的比例）。
    const float magnetic = magnetic_factor(aim_distance, params_.fov_radius_px,
                                           kMagneticGamma, kMagneticCoreRatio);
    const float gain = std::clamp(params_.aim_strength, 0.0f, 1.0f) * magnetic;

    AimTarget target{};
    target.valid = true;
    target.index = index;
    target.box = box;
    target.aim_point = anchor;
    target.box_distance = box_distance;
    target.aim_distance = aim_distance;
    target.magnetic = magnetic;
    target.strength = aim_distance * gain;  // 60Hz 单帧期望步长（比例控制；死区内实际输出为 0）
    target.head = head;
    out.target = target;

    // dt 非法或为 0：目标信息照常上报，但不推进平滑/输出。
    if (!is_finite(dt_seconds) || !(dt_seconds > 0.0f)) return out;
    const float frames = std::clamp(dt_seconds * kReferenceFps, 0.0f, kMaxFrameMultiplier);
    if (!(frames > 0.0f)) return out;

    // FOV 边界（磁力 0）或强度 0：不产生位移，并清空步长状态（避免残留惯性）。
    if (!(gain > 0.0f) || !(aim_distance > 0.0f)) {
        smooth_step_ = 0.0f;
        return out;
    }

    // 死区：进入目标中心附近后停住并清零平滑状态，避免来回抖/绕圈。
    if (aim_distance <= kAimDeadzonePx) {
        smooth_step_ = 0.0f;
        return out;
    }

    // ---- 2) 比例磁吸：以 f 帧等效增益消除剩余误差；误差越小步长越小（收敛、不越过目标） ----
    const float gain_eff = 1.0f - std::pow(1.0f - gain, frames);
    const float raw_step = aim_distance * gain_eff;

    // ---- 3) EMA 平滑（标量步长；方向始终指向当前瞄准点，不保留历史方向） ----
    const float alpha = std::clamp(params_.smoothing, 0.0f, 1.0f);
    const float alpha_eff = 1.0f - std::pow(1.0f - alpha, frames);
    float step = alpha_eff * raw_step + (1.0f - alpha_eff) * smooth_step_;

    // ---- 4) 钳制：不超过剩余距离（绝不越过目标）且不超过单帧限速 ----
    const float cap = std::min(aim_distance, kMaxAngularSpeedPx * frames);
    step = std::clamp(step, 0.0f, cap);
    if (!is_finite(step)) step = 0.0f;
    if (step <= 0.0f) {
        smooth_step_ = 0.0f;
        return out;
    }

    smooth_step_ = step;
    out.delta.dx = aim_dx / aim_distance * step;
    out.delta.dy = aim_dy / aim_distance * step;
    return out;
}

}  // namespace aim
