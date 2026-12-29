#pragma once
// 共享数据契约（纯数据 / POD 风格，无 Win32 依赖）：
//   Detection  模型输出的一个检测框（模型输入像素坐标）
//   KeyEvent   全局键盘钩子投递的按键事件
//   Frame      一帧抓屏结果（BGRA）
//   Direction  8 向身法方向 + JUMP
//   KeyMap     autoexec.cfg 解析出的 按键 <-> 方向 映射
// 所有模块只依赖本文件中的基础类型，避免模块之间互相包含实现头。
#include <cstdint>
#include <map>
#include <set>
#include <vector>
#include <algorithm>
#include <cmath>

namespace apex {

// 准星区域检测：检测只抓取客户区中心的正方形 ROI，边长直接等于用户参数 roi_side_px。
//   - 参数范围 [100, 1152] px；100 就是 100×100（不强制 32 对齐；不取整到 2×FOV+192）。
//   - 客户区短边更小时，实际 ROI 收缩到短边（center_region_for_roi），仍居中。
//   - 吸附半径不再独立配置，而是由 ROI 边长派生：
//       margin = min(96, roi_side / 6)
//       aim_radius = clamp(roi_side / 2 - margin, min(40, roi_side / 2), roi_side / 2)
//     即 ROI ≥ 576 时边距固定 96px（与旧公式一致的框体余量），小 ROI 时按 1/6 留边，
//     并保证半径不超过 ROI 半宽；ROI=100 时 margin=16、aim_radius=40。
//   - 选靶/磁吸一律使用「按实际抓取 ROI 边长派生的有效半径」（engine），因此半径永远 ≤ ROI 半宽。
//
// 旧版本参数 fov_radius_px（吸附范围）只在配置迁移时出现：迁移到新键的公式为
//   roi_side = clamp(align32(2 * ceil(clamp(fov, 40, 480)) + 192), 100, 1152)
// 即旧用户（如 fov=100）迁移后检测区域仍为 416×416；吸附半径改按上式从 416 派生（=139）。
//
// 100×100 的已知代价（用户明确要 100×100，故保留）：320 输入模型需 3.2× 上采样、416 模型需 4.16×，
// 已远离训练尺度，检测置信度可能下降；且小 ROI 下目标框更靠近裁剪边界，边缘框容易被裁掉。
inline constexpr int kRoiSideMinPx = 100;       // 最小检测区域边长（100×100 是用户明确需求）
inline constexpr int kRoiSideMaxPx = 1152;      // 最大检测区域边长（配合 2048×1152 客户区）
inline constexpr int kRoiSideDefaultPx = 608;   // 默认边长（旧默认 fov=200 -> align32(592)=608）
inline constexpr int kRoiSideAlignPx = 32;      // 仅旧配置迁移公式使用的对齐粒度
inline constexpr int kAimRadiusMarginMaxPx = 96;  // ROI 足够大时每侧保留的边距
inline constexpr double kAimRadiusMinPx = 40.0;   // 派生吸附半径下限（ROI 很小时让位于 half）
// 旧 FOV 参数的合法区间（仅迁移/兼容旧配置使用；新配置不再写入有效语义）。
inline constexpr double kAimFovMinPx = 40.0;
inline constexpr double kAimFovMaxPx = 480.0;
inline constexpr double kLegacyFovDefaultPx = 200.0;

// 旧 FOV 半径 -> 新 ROI 边长（与旧版本 detect_region_side_for_fov 完全一致，再夹到新范围）。
// 非有限值按旧默认 200；其余按旧 clamp 规则夹到 [40,480] 后 ceil、align32、clamp。
inline int legacy_fov_to_roi_side(double fov_radius_px) noexcept {
    double fov = fov_radius_px;
    if (!std::isfinite(fov)) fov = kLegacyFovDefaultPx;
    fov = std::clamp(fov, kAimFovMinPx, kAimFovMaxPx);
    const int radius = static_cast<int>(std::ceil(fov));
    int side = 2 * radius + 2 * kAimRadiusMarginMaxPx;
    side = ((side + kRoiSideAlignPx - 1) / kRoiSideAlignPx) * kRoiSideAlignPx;
    return std::clamp(side, kRoiSideMinPx, kRoiSideMaxPx);
}

// 保存时写出的旧键兼容值：让旧版本按旧公式 align32(2*fov+192) 反算出的 ROI 与新 ROI 尽量一致。
// 旧版本 fov 区间 40..480 只能表达 ROI 288..1152；更小 ROI 在旧版本中会退化成 288。
inline double legacy_fov_from_roi_side(int roi_side_px) noexcept {
    const double fov = (static_cast<double>(roi_side_px) - 2.0 * kAimRadiusMarginMaxPx) / 2.0;
    return std::clamp(fov, kAimFovMinPx, kAimFovMaxPx);
}

// 每侧边距：大 ROI 固定 96px；小 ROI 取边长 1/6，避免半径被边距吃成负数。
inline int roi_side_margin_px(int roi_side_px) noexcept {
    if (roi_side_px <= 0) return 0;
    return std::min(kAimRadiusMarginMaxPx, roi_side_px / 6);
}

// 由 ROI 边长派生的有效吸附半径（px，整数）。永远满足 0 <= radius <= roi_side/2。
// 例：100 -> 40（margin 16）；416 -> 139（margin 69）；608 -> 208（margin 96）；1152 -> 480（margin 96）。
inline double roi_derived_aim_radius_px(int roi_side_px) noexcept {
    if (roi_side_px <= 0) return 0.0;
    const int half = roi_side_px / 2;
    if (half <= 0) return 0.0;
    const int margin = roi_side_margin_px(roi_side_px);
    const int lo = std::min(static_cast<int>(kAimRadiusMinPx), half);
    int radius = half - margin;
    radius = std::clamp(radius, lo, half);  // 小 ROI 时下限让位于 half，仍保证 <= 半宽
    return static_cast<double>(radius);
}

// 检测框：坐标位于模型输入像素空间（letterbox 后的输入图，例如 640x640）。
// cx/cy 是框中心，w/h 是框宽高，score 是置信度；数值均为模型输入像素。
// class_id 是类别/检测 id：通道优先输出取各类别分数 argmax 的下标；
// 端到端 [1,N,6] 输出取第 6 列（class_id）。单类模型恒为 0；未知/非法为 -1。
struct Detection {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float score = 0.0f;
    int class_id = 0;
};

// 全局键盘低层钩子（WH_KEYBOARD_LL）投递的按键事件。
// vk 为 Win32 虚拟键码；down=true 按下 / false 抬起；
// timestamp_ms 为事件时间戳（GetTickCount64 毫秒，单调递增，供诊断/记录）。
struct KeyEvent {
    int vk = 0;
    bool down = false;
    std::uint64_t timestamp_ms = 0;
};

// 一帧抓屏结果：BGRA 像素（每像素 4 字节，行主序紧密排列，行跨度 = width * 4，无额外填充）。
// 准星区域检测模式下：width/height 为中心检测区域（裁切后）的像素尺寸；
// origin_x/origin_y 是区域左上角相对 Apex 客户区的偏移；client_width/client_height 是完整客户区尺寸。
// 整屏抓取（旧行为/测试）时 origin=0、client_width/height 可等于 width/height（或 0 表示未设置）。
struct Frame {
    std::vector<std::uint8_t> pixels;
    int width = 0;
    int height = 0;
    int origin_x = 0;       // 检测区域在客户区内的左上角 x
    int origin_y = 0;       // 检测区域在客户区内的左上角 y
    int client_width = 0;   // 完整客户区宽（目标帧/屏幕坐标基准）
    int client_height = 0;  // 完整客户区高

    bool empty() const noexcept { return pixels.empty() || width <= 0 || height <= 0; }
    void clear() noexcept {
        pixels.clear();
        width = 0;
        height = 0;
        origin_x = 0;
        origin_y = 0;
        client_width = 0;
        client_height = 0;
    }
};

// 身法方向：8 向 + 跳跃。顺序与 autoexec.cfg 动作词表对应：
//   +forward->F, +backward->B, +moveleft->L, +moveright->R, +jump->JUMP。
enum class Direction : std::uint8_t {
    F = 0,  // forward
    B,      // backward
    L,      // moveleft
    R,      // moveright
    FL,     // forward + moveleft
    FR,     // forward + moveright
    BL,     // backward + moveleft
    BR,     // backward + moveright
    JUMP,   // jump
    Count,  // 哨兵：方向总数（9）
};

inline constexpr int kDirectionCount = static_cast<int>(Direction::Count);

// 方向的规范短名（"F","B","L","R","FL","FR","BL","BR","JUMP"），用于界面显示与测试；未知返回 "?"。
inline constexpr const char* direction_name(Direction d) noexcept {
    switch (d) {
        case Direction::F: return "F";
        case Direction::B: return "B";
        case Direction::L: return "L";
        case Direction::R: return "R";
        case Direction::FL: return "FL";
        case Direction::FR: return "FR";
        case Direction::BL: return "BL";
        case Direction::BR: return "BR";
        case Direction::JUMP: return "JUMP";
        default: return "?";
    }
}

// 是否为移动方向（F/B/L/R/FL/FR/BL/BR，不含 JUMP）。
inline constexpr bool is_move_direction(Direction d) noexcept {
    return d != Direction::JUMP && d != Direction::Count;
}

// autoexec.cfg 解析产物。
//   vk_to_dirs : 物理键 vk -> 该 bind 组覆盖的方向集合（按键事件查表入口）。
//                例：'u' -> {F, R}（对应 "+forward;+moveright;"），'j' -> {JUMP}。
//   dirs_to_vk : 方向集合 -> 输出键 vk（cfg 同组 VK，用于把当前期望方向集合映射回要注入的按键）。
//                例：{F, R} -> 'u'，{JUMP} -> 'j'。
// 这样身法输出直接复用 autoexec.cfg 里已绑定的键，不需要硬编码键位。
struct KeyMap {
    std::map<int, std::set<Direction>> vk_to_dirs;
    std::map<std::set<Direction>, int> dirs_to_vk;

    bool empty() const noexcept { return vk_to_dirs.empty(); }
    void clear() noexcept {
        vk_to_dirs.clear();
        dirs_to_vk.clear();
    }

    // 查询物理键 vk 绑定的方向集合；未绑定返回 nullptr。
    const std::set<Direction>* dirs_for(int vk) const noexcept {
        const auto it = vk_to_dirs.find(vk);
        return it == vk_to_dirs.end() ? nullptr : &it->second;
    }

    // 查询方向集合对应的输出键 vk（cfg 同组 VK）；无同组绑定返回 0。
    int key_for(const std::set<Direction>& dirs) const noexcept {
        const auto it = dirs_to_vk.find(dirs);
        return it == dirs_to_vk.end() ? 0 : it->second;
    }
};

}  // namespace apex
