#pragma once
// 自瞄纯逻辑（无 Win32 依赖、无全局状态、dt 可注入）：磁吸微吸附 + 收敛防打转。
//
// 坐标约定
//   - 输入 detections 必须是「屏幕像素坐标」（调用方完成模型输入像素 -> 屏幕像素映射）。
//   - 准星位置由调用方传入（通常为屏幕中心）。
//   - FOV 准入（选目标）按「目标框中心 (cx, cy) 到准星的欧氏距离」判断是否 <= fov_radius_px。
//     注意：fov_radius_px 自 ROI 单参数改造起是由检测区域边长 roi_side_px 派生的「有效吸附半径」，
//     不再独立配置；engine 按实际抓取 ROI 计算，保证半径 <= ROI 半宽。
//   - 磁性吸力按「准星 -> 目标最佳瞄点（头/胸）的实际距离 d_aim」计算。
//   - 瞄点在框内按骨骼优先估算（模型无关键点）：head = 框顶向下 15%，chest = 框顶向下 38%。
//     瞄准位置（head/chest）是 4 个用户参数之一；单帧内不会自动切换部位。
//
// 磁吸模型（4 个行为参数：roi_side_px（派生 fov_radius_px） / aim_strength / smoothing / prefer_head）
//   先固定内部常量：core = 0.25（核心区占 FOV 比例）、gamma = 1.5、max_step = 40 px/帧、deadzone = 0.75 px。
//   x = d_aim / fov_radius_px
//   magnetic = 1                                            (x <= core，核心区：满磁力)
//            = ((1 - x) / (1 - core)) ^ gamma               (core < x < 1，边缘弱吸)
//            = 0                                            (x >= 1，FOV 外不吸)
//   gain = aim_strength * magnetic                          (0..1，每标准帧消除剩余误差的比例)
//   raw_step = d_aim * (1 - (1 - gain)^frames)              (按剩余距离比例收敛；d_aim -> 0 时 step -> 0)
//   smooth_step = alpha_eff * raw_step + (1 - alpha_eff) * prev_step
//   step = min(smooth_step, d_aim, max_step * frames)       (不越过目标、单帧限速)
//   delta = (aim_point - crosshair) / d_aim * step
//   若 d_aim <= deadzone：step = 0 并清零平滑状态（死区，避免准星在目标中心附近来回抖/绕圈）。
//
// 防打转说明：
//   - 旧实现把「磁力」当作固定大小的步长（核心区内可达 47 px/帧），靠近目标时一步跨过、下一帧反向，
//     形成绕圈/振荡。现在步长按剩余误差比例收敛并强制不超过剩余距离：距离任何时刻单调不增，不会越过目标。
//   - 平滑状态是标量步长（不保留旧方向），方向永远取当前「准星 -> 瞄准点」；不会因历史方向产生绕行。
//   - 候选目标带时间滞回：上一帧目标仍存在（IoU >= 0.2、同类、FOV 内）时保持选中，避免两个候选间跳变；
//     瞄准部位由参数固定，不会在头/胸间自动切换。
//   - 死区（0.75 px）+ 不超过剩余距离的钳制，保证接近目标后收敛并停住。
//
// 时间注入
//   dt_seconds 换算成 60Hz 标准帧倍数 f = clamp(dt_seconds * 60, 0, 4)。
//   只传默认值时 f = 1。alpha_eff = 1 - (1 - smoothing)^f；gain 的 f 帧等效为 1 - (1 - gain)^f；
//   限速上限 = max_step * f。dt <= 0 或非有限：不推进状态，delta 恒为零。
//
// 触发语义
//   - set_trigger(false)（松开）立即复位平滑与目标跟踪；松开期间 update 恒为零输出、无目标。
//   - set_trigger(true)（按住）开始一次新按持，第一帧从零状态起算；按住期间 set_trigger(true) 不复位。
//   - 按住期间无目标 / 空输入：零输出并复位平滑状态。
//   - 目标切换（选中对象变化 / 与上一帧目标 IoU < 0.2 / 类别变化）：复位平滑步长。
//   - reset() 只复位平滑与目标跟踪，不改变 trigger_。
//
// 目标类别（26s 模型多检测 id）
//   0=敌人 1=队友 2=倒地 3=装置。调用方应先用 filter_by_class_priority() 按优先级筛选
//   （默认 {0,2}：敌人优先→倒地；队友/装置不选），再交给 Aim::update；Aim 对类别透明，
//   仅用 class_id 做目标连续性与切换判断。单类别 640 Apex.onnx（class_id 恒 0）行为不受影响。

#include "config.hpp"
#include "types.hpp"

#include <string_view>
#include <vector>

namespace aim {

// 内部固定常量（不作为用户滑块参数）。
inline constexpr float kMagneticCoreRatio = 0.25f;  // 核心区占 FOV 的比例
inline constexpr float kMagneticGamma = 1.5f;       // 核心区外衰减指数
inline constexpr float kMaxAngularSpeedPx = 40.0f;  // 单标准帧位移上限（参考 MAX=40 px）
inline constexpr float kAimDeadzonePx = 0.75f;      // 收敛死区：进入后输出 0 并清零平滑状态

// AppConfig 瞄准段的纯逻辑副本：只有 4 个行为参数。
struct AimParams {
    float fov_radius_px = 208.0f;   // ① 有效吸附半径（px，由 ROI 边长派生；默认 ROI 608 -> 208）
    float aim_strength = 0.35f;     // ② 吸附强度 ∈ (0,1]：核心区每帧消除剩余误差的比例
    float smoothing = 0.35f;        // ③ 平滑 EMA α ∈ (0,1]：越小越稳、越大越跟手
    bool prefer_head = true;        // ④ 瞄准位置：true = 头部；false = 胸部
};

struct AimPoint {
    float x = 0.0f;
    float y = 0.0f;
};

// 本帧应注入的相对鼠标位移（屏幕 px，已完成磁吸比例、EMA 与限速/不越界钳制）。
struct MouseDelta {
    float dx = 0.0f;
    float dy = 0.0f;
};

// 当前目标信息。valid=false 时其余字段无意义（index=-1）。
struct AimTarget {
    bool valid = false;
    int index = -1;               // 在传入 detections 中的下标
    apex::Detection box{};        // 原始检测框（屏幕 px，含 class_id）
    AimPoint aim_point{};         // 估算的骨骼瞄点（屏幕 px）
    float box_distance = 0.0f;    // 框中心到准星距离（FOV 准入 / 状态显示）
    float aim_distance = 0.0f;    // 最佳瞄点到准星距离（磁性曲线使用）
    float magnetic = 0.0f;        // 归一化磁性系数 ∈ [0,1]（核心区=1，FOV 边界=0）
    float strength = 0.0f;        // 本帧期望步长（px/帧，按剩余误差比例、未平滑/未限速）= d_aim * gain_eff
    bool head = true;             // 是否头部瞄点
};

struct AimOutput {
    MouseDelta delta{};     // 本帧输出位移；未触发 / 无目标 / 死区内为零
    AimTarget target{};     // 当前目标信息；未触发 / 无目标时 valid=false
    bool triggered = false; // 本次 update 时触发键是否按住
};

// AppConfig -> AimParams（非法值在此清洗，不抛异常）。
AimParams params_from_config(const config::AppConfig& cfg) noexcept;

// 归一化磁性系数 ∈ [0,1]：核心区(x<=core)=1；core<x<1 时 ((1-x)/(1-core))^gamma；x>=1 时为 0。
// 参数非法 / 非有限 / fov<=0 / gamma<=0 时返回 0。单调不增。
float magnetic_factor(float distance_px, float fov_radius_px, float gamma = kMagneticGamma,
                      float core_ratio = kMagneticCoreRatio) noexcept;

// 骨骼瞄点估算（框内）：x = 框中心 x；y = 框顶 + 比例 * 框高。
//   head  = 框顶向下 15%  chest = 框顶向下 38%；无效框返回 (0, 0)。
AimPoint bone_point(const apex::Detection& box, bool head) noexcept;

// 在 detections 中选 FOV 内框中心离准星最近的有效框，返回下标；无目标返回 -1。
// 有效框 = cx/cy/w/h 有限且 w>0、h>0；FOV 内 = 框中心距离 <= fov_radius_px。
// 等距时取 score 高者，再等取下标小者。（Aim::update 会在此之上做目标滞回保持。）
int select_target(const std::vector<apex::Detection>& detections,
                  float crosshair_x,
                  float crosshair_y,
                  float fov_radius_px) noexcept;

// 解析类别优先级字符串（逗号/分号/空白分隔的非负整数；保持顺序并去重；空串 -> 空）。
std::vector<int> parse_class_priority(std::string_view text);

// 按类别优先级筛选候选框（多类别/多检测 id；26s 模型 0=敌人 1=队友 2=倒地 3=装置）：
//   - priority 为空：不筛类别，返回所有有效且在 FOV 内的框；
//   - 否则按 priority 从高到低，找第一个在 FOV 内存在有效框的类别，仅返回该类别中有效且在 FOV 内的框。
//     不在列表中的类别永不返回；高优先级类别在场时不会混入低优先级类别。
std::vector<apex::Detection> filter_by_class_priority(const std::vector<apex::Detection>& detections,
                                                      float crosshair_x,
                                                      float crosshair_y,
                                                      float fov_radius_px,
                                                      const std::vector<int>& class_priority);

class Aim {
public:
    Aim() = default;
    explicit Aim(const AimParams& params) noexcept { set_params(params); }

    // 设置参数（清洗非法值）；可在按住期间随时调用，平滑状态保留。
    void set_params(const AimParams& params) noexcept;
    const AimParams& params() const noexcept { return params_; }

    // 按住触发、松开复位；状态切换时复位平滑状态与目标跟踪。
    void set_trigger(bool down) noexcept;
    bool trigger() const noexcept { return trigger_; }

    // 复位平滑状态与目标跟踪（不清 trigger_）。
    void reset() noexcept;

    // 计算一帧输出。detections 为屏幕像素坐标；dt_seconds 见文件头时间注入约定。
    AimOutput update(const std::vector<apex::Detection>& detections,
                     float crosshair_x,
                     float crosshair_y,
                     float dt_seconds = 1.0f / 60.0f) noexcept;

private:
    AimParams params_{};
    bool trigger_ = false;
    int target_index_ = -1;      // 上一帧选中的目标下标；-1 = 无目标
    apex::Detection last_box_{}; // 上一帧选中的目标框（用于目标滞回/连续性/防抖）
    float smooth_step_ = 0.0f;   // 标量 EMA 平滑步长（px/帧；不保留旧方向，防绕圈）
};

}  // namespace aim
