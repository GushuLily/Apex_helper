#pragma once
// 引擎集成层（t7）：把抓屏(t2)、推理(t3)、自瞄(t4)、身法(t5)、输出(t6)编排成可运行的引擎。
//
// 线程模型（Engine::start 之后）：
//   - capture 线程 ：CaptureFeed 持续抓屏（AcquireNextFrame + GPU 裁切 + Map 回读）→ 最新帧邮箱
//                    （aim 线程来不及时覆盖旧帧并计 dropped；抓屏等待/回读与推理并行）。
//   - aim 线程     ：从 CaptureFeed 取最新帧 -> Detector::predict -> 置信度/类别感知 NMS
//                    -> 类别优先级过滤 + 模型像素到画面像素映射 -> Aim::update（磁性微吸附，触发键按住才输出）
//                    -> Backend::move_mouse。
//                    模型相关配置（路径/provider/设备/归一化）变化时自动重建 Detector。
//   - hook 线程    ：安装 WH_KEYBOARD_LL 并泵消息（钩子回调只做入队与热键切换），
//                    同步身法开关 / 重新解析 autoexec.cfg / 发布身法状态。
//                    独立于身法 tick 线程，避免后端的阻塞调用拖延钩子回调。
//   - strafe 线程  ：StrafeController::run()（物理 WASD/Space → cfg 键输出 + 方向切换过渡 +
//                    按住 Space 的 Lurch/Turbo Jump 连发；退出时抬起注入键）。
//   - output 线程  ：按输出配置（backend/ip/port/连接码）初始化/切换后端；kmnet 断线自动重连由后端负责。
//
// 配置：Engine 持有 shared_ptr<const AppConfig> 快照，set_config() 原子替换（内部先 clamp）。
//       各线程每轮读取快照，因此瞄准参数等立即生效；需要重建的资源按关键字段变化触发。
// 触发：触发键（config.trigger_vk，默认 VK_XBUTTON2）的按住状态由 aim 线程每帧用 GetAsyncKeyState 轮询，
//       WH_KEYBOARD_LL 只看键盘，鼠标侧键靠轮询；按住才向 Aim 输出位移。
// 状态：status() 加锁复制共享 Status，并合并输出后端的实时就绪状态。
// 热键：叠加层显隐热键来自 config.overlay_hotkey_vk（默认 INSERT）；按键捕获期间可临时抑制。
// 输出：BackendRouter 串行转发 move_mouse/key 到当前真实后端，并与后端替换互斥；身法控制器固定
//       获得 Kmnet 语义的回声抑制（详见 engine.cpp 中 BackendRouter 的说明）。
#include "config.hpp"
#include "types.hpp"

#include <atomic>
#include <memory>
#include <set>
#include <string>

namespace engine {

// 引擎对界面暴露的只读状态快照（由各工作线程填充；status() 返回加锁副本）。
struct Status {
    bool running = false;
    // 叠加层 / 输入钩子
    bool overlay_visible = true;
    bool hook_active = false;
    // 抓屏
    bool apex_found = false;
    bool capture_active = false;
    bool capture_fallback = false;
    std::string capture_mode;
    int frame_width = 0;          // 中心检测区域宽（准星区域检测裁切后的帧）
    int frame_height = 0;         // 中心检测区域高
    int frame_origin_x = 0;       // 检测区域左上角在客户区内的偏移
    int frame_origin_y = 0;
    int frame_client_width = 0;   // 完整客户区尺寸
    int frame_client_height = 0;
    int roi_side_px = 0;          // 当前配置的检测区域边长（ROI，px）
    int aim_radius_px = 0;        // 按实际抓取 ROI 派生的有效吸附半径（px；<= 实际 ROI/2）
    std::string capture_error;
    // 模型 / 推理
    bool model_ready = false;
    std::string provider;
    std::string output_layout;
    std::string model_error;
    std::string fallback_reason;
    std::string model_classes;         // 模型内嵌类别表（如 "0=敌人 · 1=队友 · 2=倒地 · 3=装置"；无则空）
    // 主循环性能
    double fps = 0.0;
    double inference_ms = 0.0;
    // 推理管线分段（最近一个完整 ~1 秒窗口的平均值，单位 ms；ai_fps = 窗口内实际处理帧率）。
    // 各阶段含义见 engine.cpp 的 AiStage；interval 为相邻已处理帧的完整间隔（含等待）。
    // 抓屏在 CaptureFeed 后台线程进行：ai_acquire_ms 是该线程 acquire 的并发参考（不计入
    // ai_wait_ms/其他阶段）；ai_wait_ms 是 aim 线程等待新帧的时间（无新帧时复用旧帧，通常≈0）。
    double ai_fps = 0.0;              // 窗口内实际 aim 迭代速率（含无新帧复用旧帧的推理；复用时不再等帧）
    double ai_fps_stable = 0.0;      // 最近 3 个 1 秒窗口的滑动平均 FPS（展示更稳）
    int ai_frames = 0;               // 窗口内成功完成的推理次数（含复用旧帧）
    int ai_model_size = 0;           // 模型输入边长
    double ai_interval_ms = 0.0;     // 整帧间隔（含等待）
    double ai_acquire_ms = 0.0;      // 抓屏线程 acquire EMA（含等新帧+回读；与推理并行，非相加阶段）
    double ai_preprocess_ms = 0.0;   // letterbox + 缩放 + 归一化
    double ai_run_ms = 0.0;          // ONNX Runtime Session::Run
    double ai_decode_ms = 0.0;       // 输出张量解码
    double ai_post_ms = 0.0;         // 置信度过滤 + 同类去重 + 类别统计 + 区域坐标→客户区屏幕坐标
    double ai_aim_ms = 0.0;          // 类别优先级过滤 + Aim::update + 触发键轮询 + 鼠标位移输出
    double ai_wait_ms = 0.0;         // aim 线程等待新帧（仅在无可复用旧帧时阻塞；复用旧帧时≈0）
    double ai_pace_ms = 0.0;         // 推理目标帧率限速等待（预算 1000/target_fps，忙完补齐）
    double ai_other_ms = 0.0;        // 其余循环/状态发布开销（interval - 其余阶段）
    unsigned long long ai_capture_dropped = 0;  // capture 线程因消费者来不及时覆盖丢弃的旧帧总数
    unsigned long long ai_cap_reused = 0;       // 最近 ~1 秒窗口内“无新帧、复用上一帧”的次数
    double ai_cap_reuse_age_ms = 0.0;           // 窗口内复用帧的平均帧龄（ms，自抓屏产出起算）
    // 抓屏线程分段（最近 ~1 秒窗口平均，ms；与推理并行，不计入上面的相加阶段）：
    double ai_cap_frame_wait_ms = 0.0;      // AcquireNextFrame 等新帧（含无新帧重试）
    double ai_cap_gpu_copy_ms = 0.0;        // CopySubresourceRegion 提交（staging 路径）
    double ai_cap_map_wait_ms = 0.0;        // Map 等待 GPU 回读（staging 路径）
    double ai_cap_memcpy_ms = 0.0;          // staging → Frame CPU 拷贝（staging 路径）
    double ai_cap_gpu_preprocess_ms = 0.0;  // 零拷贝 GPU 预处理（D3D11 compute 提交+完成等待）
    unsigned long long ai_cap_attempts = 0;     // 窗口内 AcquireNextFrame 调用次数
    unsigned long long ai_cap_timeouts = 0;     // 窗口内超时无新帧次数
    unsigned long long ai_cap_cursor_only = 0;  // 窗口内仅光标更新次数
    std::string ai_cap_path;                    // "zero-copy" | "staging" | "gdi"
    std::string ai_capture_env;                 // 抓屏环境诊断（启动/变化时写日志）
    std::string ai_gpu_note;                    // 零拷贝绑定/回退说明（空 = 正常）
    bool ai_zero_copy = false;
    int ai_target_fps = 0;                      // 推理目标帧率（config.target_fps）
    // 瞄准
    int detection_count = 0;
    bool trigger_down = false;
    bool target_valid = false;
    float target_cx = 0.0f;      // 目标框中心（画面像素）
    float target_cy = 0.0f;
    float target_aim_x = 0.0f;   // 估算瞄点（画面像素）
    float target_aim_y = 0.0f;
    float target_distance = 0.0f; // 框中心到准星距离（px）
    float target_strength = 0.0f; // 当前吸力（px/帧）
    float target_score = 0.0f;
    bool target_head = true;
    int target_class_id = -1;        // 当前目标类别/检测 id（无目标 -1）
    std::string target_class_name;   // 模型 metadata 类别名（无/未命名则空）
    float target_magnetic = 0.0f;    // 当前目标归一化磁性系数 ∈ [0,1]（核心区=1，FOV 边界=0）
    // 吸附状态 / 候选统计
    int aim_candidates = 0;              // 按类别优先级筛选后、FOV 内有效候选框数（当前类别）
    bool aim_magnetic = false;           // 触发键按住且目标 strength>0：磁性吸附生效中
    std::string detection_class_summary; // 过阈值+NMS 后按类别的检出统计（如 "敌人 2 · 队友 1"；无则空）
    float delta_dx = 0.0f;       // Aim 本帧输出位移（未取整）
    float delta_dy = 0.0f;
    int sent_dx = 0;             // 实际提交给后端的整数位移
    int sent_dy = 0;
    bool output_ok = false;
    // 身法
    bool strafe_enabled = true;
    std::set<apex::Direction> strafe_directions;
    std::set<int> strafe_injected_keys;
    bool strafe_transition_active = false; // 方向集合变化后的过渡计时进行中
    bool strafe_lurch_active = false;      // 按住 Space：Lurch 脉冲状态机已激活
    bool strafe_lurch_phase_down = false;  // Lurch 当前相位：true = 按下移动键，false = 抬起
    bool strafe_turbo_jump_active = false;     // 按住 Space：Turbo Jump 连发状态机已激活
    bool strafe_turbo_jump_phase_down = false; // Turbo Jump 当前相位：true = J 按下，false = J 抬起
    int keymap_bindings = 0;     // 键位映射条数（vk_to_dirs.size()）
    std::string strafe_error;
    // 输出
    std::string backend_kind;    // "kmnet" / "sendinput"
    bool backend_ready = false;
    std::string backend_status;
    std::string backend_error;
};

class Engine {
public:
    using ConfigPtr = std::shared_ptr<const config::AppConfig>;

    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // 启动全部工作线程（不阻塞）。失败返回 false（*err 为原因）；停止后可再次 start()。
    bool start(const config::AppConfig& initial_config, std::string* err = nullptr);
    // 停止并等待全部线程退出（幂等）：身法线程退出前抬起注入键，随后关闭输出后端。
    void stop();
    bool running() const noexcept;

    // 原子替换配置快照（内部 clamp 后保存）。即时生效：瞄准参数下一帧生效；
    // 模型/身法/输出按关键字段变化触发重建。
    void set_config(const config::AppConfig& cfg);
    ConfigPtr config() const;

    // 当前状态快照（合并输出后端实时状态）。
    Status status() const;
    // 最近一次解析出的键位映射（GUI 键位表）。
    apex::KeyMap keymap() const;

    // 请求身法线程重新读取 autoexec.cfg（"重新解析"按钮）。
    void request_strafe_reload();

    // 叠加层显隐（INSERT 热键或界面按钮）。
    void toggle_overlay();
    void set_overlay_visible(bool visible);
    bool overlay_visible() const noexcept;

    // 按键捕获期间临时抑制全局显隐热键（INSERT），避免捕获按键时误触发。
    void set_hotkey_capture(bool capturing);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine
