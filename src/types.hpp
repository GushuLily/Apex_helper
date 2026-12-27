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

namespace apex {

// 准星区域检测（与 message.txt 参考一致）：检测只抓取客户区中心的正方形区域。
//   区域边长 = 2×吸附范围(FOV 半径) + 两侧各 96px 边距，向上对齐到 32 的倍数，
//   再夹到 [288, 1152] 与客户区短边以内；这样 FOV 边缘目标（含完整框体余量）一定落在区域内。
//   FOV 参数范围 [40, 480] 与最大边长 1152 配套：在最小支持的 2048×1152 客户区下，
//   FOV=480 时边长恰为 1152，仍保留 96px 边距。
inline constexpr int kDetectRegionMarginPx = 96;   // FOV 外每侧额外边距（px）
inline constexpr int kDetectRegionAlignPx = 32;    // 区域边长对齐粒度（YOLO stride 32）
inline constexpr int kDetectRegionMinSidePx = 288; // 最小边长（FOV=40 时 2*40+192=272 -> 288）
inline constexpr int kDetectRegionMaxSidePx = 1152; // 最大边长（FOV=480 时 2*480+192=1152）
inline constexpr double kAimFovMinPx = 40.0;
inline constexpr double kAimFovMaxPx = 480.0;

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
