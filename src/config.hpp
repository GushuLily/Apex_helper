#pragma once
// 配置契约：AppConfig 是所有可调参数的唯一事实来源（默认值 + 合法区间见 clamp）。
//
// JSON 持久化：exe 所在目录下的 config.json（UTF-8、无 BOM、2 空格缩进）。
// JSON 键名与结构体字段名完全一致（snake_case），例如：
//   { "model_path": "apex_v26m_416_fp16.onnx", "provider": "auto", "roi_side_px": 608,
//     "aim_strength": 0.35, "smoothing": 0.35, "bone_preference": "head", ... }
// 加载语义：
//   - 文件不存在 / 不是合法 JSON / 根不是对象 -> 返回 false，out 重置为默认值，err 说明原因；
//   - 合法对象 -> 返回 true，按字段合并（缺失/类型不符的字段保留默认值，未知字段忽略），
//     最后统一 clamp；文件带 UTF-8 BOM 也能读取。
//   - 旧配置迁移：没有 roi_side_px 但有旧的 fov_radius_px 时，按旧 ROI 公式
//     align32(2*ceil(clamp(fov,40,480))+192) clamp 到 [100,1152] 迁移，使旧用户检测区域不变；
//     两个键同时存在时以 roi_side_px 为准。
// 保存语义：先对副本 clamp 再写盘，因此写出的值一定合法。
//   写出 roi_side_px（新语义）并同时写出兼容镜像 fov_radius_px = clamp((roi_side-192)/2, 40, 480)，
//   让旧版本程序按旧公式反算出的检测区域与新 ROI 一致（旧版本只有 288..1152 的 ROI 表达能力）。
#include <string>

#include "types.hpp"

namespace config {

// 身法节奏参数的合法区间与默认值（UI、控制器与配置 clamp 共用，避免三处范围漂移）。
inline constexpr int kTransitionMsMin = 0;
inline constexpr int kTransitionMsMax = 200;
inline constexpr int kTransitionMsDefault = 50;
inline constexpr int kLurchMsMin = 5;
inline constexpr int kLurchMsMax = 100;
inline constexpr int kLurchDownMsDefault = 30;
inline constexpr int kLurchUpMsDefault = 20;
inline constexpr int kTurboJumpMsMin = 5;
inline constexpr int kTurboJumpMsMax = 100;
inline constexpr int kTurboJumpDownMsDefault = 13;
inline constexpr int kTurboJumpUpMsDefault = 11;
inline constexpr int kTurboJumpStartDelayMsMin = 50;
inline constexpr int kTurboJumpStartDelayMsMax = 500;
inline constexpr int kTurboJumpStartDelayMsDefault = 150;
// 推理目标帧率（aim 循环自限速；预算 = 1000/target_fps ms，忙完等待补齐，超预算不追帧）。
// 300+ 在绝大多数机器上等价于“尽量快”；默认 240 给足余量又不至于无上限空耗。
inline constexpr int kTargetFpsMin = 30;
inline constexpr int kTargetFpsMax = 500;
inline constexpr int kTargetFpsDefault = 240;

struct AppConfig {
    // ---- 模型 / 推理 ----
    // ONNX 模型路径（相对 exe 目录；绝对路径原样使用）。
    // 默认值必须与仓库根/随包模型一致：apex_v26m_416_fp16.onnx（26m 多类别，416 输入，FP16 权重、
    // FP32 输入输出保持零拷贝兼容；相对 FP32 版 run 约快 2–3 倍）。同目录的 apex_v26m_416.onnx
    // 是 FP32 回退模型：默认 FP16 缺失或加载失败时引擎会自动回退并提示。
    // 若模型文件被用户换掉（如 apex_v26s_320.onnx / 640 单类别），在配置里改这一项即可。
    std::string model_path = "apex_v26m_416_fp16.onnx";
    bool input_255 = false;                 // 预处理归一化：false = /255 → [0,1]；true = 保留 0..255
    std::string provider = "auto";          // 执行提供者：auto（DirectML 优先，失败回退 CPU）| directml | cpu
    int dml_device_id = 0;                  // DirectML 适配器序号（0 = 系统默认）
    double conf_threshold = 0.5;            // 置信度阈值（低于该值的检测框丢弃）
    // 推理循环目标帧率：aim 线程每帧预算 1000/target_fps ms，忙完等待补齐；超预算不追帧。
    // 范围 30..500（500 ≈ 不设限）。抓屏/推理不受显示器刷新率约束，此参数是整个循环的负载上限。
    int target_fps = kTargetFpsDefault;

    // ---- 磁吸瞄准：只保留 4 个行为参数（屏幕像素空间，准星 = 屏幕中心；按住 trigger_vk 才生效） ----
    // 内部固定常量（不再作为滑块）：磁性核心区=25% 吸附半径、边缘衰减指数 1.5、单帧限速 40 px、
    // 收敛死区 0.75 px、NMS IoU 0.45、目标类别策略=敌人(0)优先→倒地(2)，忽略队友(1)/装置(3)。
    // 与 message.txt 参考的对应：吸附强度≈SCALE、ROI 边长≈抓取范围（吸附半径由其派生）、平滑≈EMA_ALPHA、
    // 瞄准位置≈POST_X/POST_Y（头部/胸部最佳点）；DAMP_F/RENDER/MAX 采用内部默认。
    // ① 检测区域 ROI 边长 (px)：客户区中心的正方形区域，边长 = 本值（100 就是 100×100；允许非 32 对齐）。
    //    范围 100..1152；客户区短边更小时实际 ROI 收缩到短边。吸附半径不再独立配置，由 ROI 派生：
    //      margin = min(96, roi_side/6)
    //      aim_radius = clamp(roi_side/2 - margin, min(40, roi_side/2), roi_side/2)
    //    （实现见 types.hpp 的 roi_derived_aim_radius_px；engine 使用按实际 ROI 派生的有效半径）。
    int roi_side_px = apex::kRoiSideDefaultPx;  // 608 = 旧默认 fov=200 对应的 ROI
    double aim_strength = 0.35;             // ② 吸附强度 0.05..1.0（UI 5..100%）：核心区每帧消除剩余误差的比例
    double smoothing = 0.35;                // ③ 平滑 EMA α 0.05..1.0（UI 5..95%）：越小越稳、越大越跟手
    int trigger_vk = 0x06;                  // 触发键 VK：按住才输出（不计数为瞄准行为参数）
    std::string bone_preference = "head";   // ④ 瞄准位置：head = 头部估算点 | chest = 上胸估算点

    // ---- 身法（物理 WASD/Space → cfg 键输出 + 按住 Space 触发 Lurch 脉冲；无 SOCD） ----
    bool strafe_enabled = true;             // 身法工具总开关
    std::string strafe_cfg_path = "autoexec.cfg";  // 游戏侧绑定文件（相对 exe 目录；键位映射真源）
    // 方向切换过渡：旧移动方向集合 ∪ 新移动方向集合 先输出 transition_ms，再稳定到新集合；
    // 0 = 关闭过渡（瞬时切换，保留 V1.0 旧行为）。仅影响移动键，不参与 JUMP 状态机。
    int transition_ms = kTransitionMsDefault;
    // Lurch 连发：按住 Space 时移动键的按下 / 抬起时长（全局共用，所有方向同一节奏）。
    int lurch_down_ms = kLurchDownMsDefault;
    int lurch_up_ms = kLurchUpMsDefault;
    // Turbo Jump 连发：按住 Space 后先保持 J 的启动延迟，再按 down/up 时长循环。
    int turbo_jump_start_delay_ms = kTurboJumpStartDelayMsDefault;
    int turbo_jump_down_ms = kTurboJumpDownMsDefault;
    int turbo_jump_up_ms = kTurboJumpUpMsDefault;

    // ---- 输出 ----
    std::string output_backend = "kmnet";   // 输出后端：kmnet（kmBoxNet，主）| sendinput（SendInput，备用）
    std::string kmnet_ip = "192.168.2.188"; // kmBoxNet 设备 IP
    int kmnet_port = 4240;                  // kmBoxNet 设备端口
    std::string kmnet_mac = "B1D97019";     // kmBox 屏幕显示的连接码/MAC（kmNet_init 第三参）

    // ---- 界面 ----
    int overlay_hotkey_vk = 0x2D;           // 叠加层显示切换热键 VK（0x2D = VK_INSERT）
    double ui_scale = 1.0;                  // ImGui 界面缩放（0.5 .. 3.0）
};

// 默认配置（值见上方成员默认初始化）。
AppConfig default_config();

// 就地夹紧/校验：非法枚举回退默认值；数值夹到合法区间；非有限浮点回退默认值；空路径回退默认值。
void clamp(AppConfig& cfg);

// 从任意路径加载（见文件头语义）。失败时 out = 默认值且 err 非空。
bool load_config(const std::string& path, AppConfig& out, std::string& err);

// 写入任意路径（UTF-8 无 BOM、2 空格缩进、末尾换行；写出前 clamp 副本）。
bool save_config(const std::string& path, const AppConfig& cfg, std::string& err);

// exe 所在目录（UTF-8，无末尾分隔符）。
std::string exe_dir();

// exe 旁的 config.json 完整路径（exe_dir()/config.json）。
std::string config_path();

// 应用默认配置路径的便捷封装：load_app_config 失败时 out = 默认值；save_app_config 写入 exe 旁 config.json。
bool load_app_config(AppConfig& out, std::string& err);
bool save_app_config(const AppConfig& cfg, std::string& err);

// 相对路径解析：p 为空返回空；p 为绝对路径原样返回；否则返回 base_dir/p。
std::string resolve_path(const std::string& base_dir, const std::string& p);

}  // namespace config
