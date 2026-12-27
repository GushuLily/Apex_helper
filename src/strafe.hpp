#pragma once
// 身法模块：autoexec.cfg 子集解析 + 物理 WASD/Space → cfg 键输出 + 方向切换过渡 +
// Lurch / Turbo Jump（按住 Space）+ 输出差分。
//
// 按键流（关键）：
//   1) 全局键盘钩子只观察、不拦截：物理按键照常直达游戏；仓库根 autoexec.cfg 里 unbind 了
//      w/a/s/d/space，游戏本身不响应这些物理键。身法控制器通过注入 cfg 绑定的键（j/k/l/o/p/u/y/i/h 等）
//      来让角色移动/跳跃。
//   2) 物理 W/A/S/D 内置映射为方向 F/B/L/R，Space 映射为 JUMP——不依赖 cfg 是否 bind 了物理键
//      （cfg 只决定「方向集合 → 输出哪个键」）。物理按下 cfg 中 bind 的键（如 j/k/l/o/p…）也按其方向组
//      参与方向并集（同一键既可直达游戏，也可作为方向输入）。已删除 SOCD：相反方向直接并集，不做冲突消解。
//   3) 方向集合 → 输出键：desired_keys() 取 cfg 中同组绑定的可注入键；无同组时按组贪心拆分覆盖。
//      只注入「当前没有被物理按住」的输出键（物理按住时游戏已直接收到该键，不重复注入）；
//      先抬后按、按 VK 升序；后端失败不记账，下一 tick 重试。
//
// 方向切换过渡（V1.1，只作用于移动键；JUMP 状态机不参与）：
//   - 跟踪物理移动方向集合（F/B/L/R，排除 JUMP）。集合变化时取「当前生效移动方向 ∪ 新物理移动方向」
//     作为过渡输出，持续 transition_ms 后稳定为新物理集合。例：W→A 时先输出 {F}∪{L}={F,L}（cfg 对角键 y），
//     再稳定为 {L}（k）；W→WA 时并集仍是 WA，因此输出无缝；任意 A→B 组合走同一通用路径。
//   - 抬起同样触发过渡：{W}→{} 先保持 W 共 transition_ms 再抬起。若在保持期间又按 A，则旧方向按
//     「当前仍生效集合」计，得到 W∪A=WA，再稳定到 A；这覆盖了先抬 W 再按 A 的手势。
//   - 过渡中再次变化：立即按「该次变化前的物理移动集合 ∪ 新物理集合」替换过渡目标并从本 tick
//     重新计时；若此前已完全抬起（物理集合为空、仍处在抬起过渡中），则以上一过渡仍生效的集合衔接。
//     旧计时作废、不排队多个过渡，也不累积更早的历史方向。全部由集合并集与 desired_keys 处理。
//   - transition_ms=0：不建立过渡，物理集合直接生效（V1.0 的瞬时切换行为）。
//   - 协同：过渡计时与 Lurch/Turbo Jump 相位计时相互独立，只改变「移动方向集合」的选择。
//     Lurch 激活时，过渡集合仍只在按下相位输出移动键；Turbo Jump 的 J 输出只由 JUMP 与自身相位决定。
//
// Lurch 与 Turbo Jump（都按住 Space，hold 语义；不是只看按下沿）：
//   - Lurch：按住 Space 期间，当前移动方向（由物理 WASD 或 cfg 方向键给出）对应的输出键按脉冲循环：
//     按下 lurch_down_ms（默认 30ms）→ 抬起 lurch_up_ms（默认 20ms）→ 再按下 …；
//     没有移动方向时不产生位移脉冲；松开 Space 立即退出脉冲，移动键恢复常按；
//     首次按住 Space 的当拍即处于「按下相位」。
//   - Turbo Jump（连发跳跃，沿用 legacy STRAFE_TURBO_JUMP_* 默认节奏）：
//     按住 Space 后先让 JUMP 输出键（cfg 中 j）保持按下 turbo_jump_start_delay_ms（默认 150ms，
//     保证轻点 Space 是一次完整跳跃），随后进入连发：按下 turbo_jump_down_ms（13ms）→
//     抬起 turbo_jump_up_ms（11ms）→ 循环；松开 Space 立即停止并抬起 J。
//     autoexec.cfg 只定义 j=+jump（按住语义），未定义 toggle/alias/连发时序；连发节奏取自 legacy 默认值。
//     turbo_jump_enabled=false 时 Space 按住 = 普通 J 长按。
//   - 两者共用同一个 Space hold 触发，但相位计时相互独立（Lurch 管移动键、Turbo Jump 管 J）；
//     脉冲只作用于「注入」的输出键：若某输出键正被物理按住，仍由物理键直达、不参与脉冲。
//
// 数据流：
//   hook（hook.hpp，WH_KEYBOARD_LL）--KeyEvent--> StrafeController::push_event（钩子线程，O(1) 入队）
//   StrafeController::tick(now)/run()（身法线程）：事件 -> 物理按住集合 -> 方向集合 -> desired_keys
//     -> 去掉物理按住的输出键 -> 与已注入集合差分 -> output::Backend::key。
//
// 关于 kmnet 硬件回声：kmBox 的注入按键会以「真实 HID」身份再次被 WH_KEYBOARD_LL 看到
//   （SendInput 注入带 LLKHF_INJECTED，钩子已过滤）。后端为 Kmnet 时，控制器忽略「当前已由
//   本控制器注入按下、且不在物理按下表中」的键事件，避免自激循环。
#include "output.hpp"
#include "types.hpp"
#include "config.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>

namespace strafe {

// 滚轮伪 VK：Win32 未定义鼠标滚轮的 VK，WH_KEYBOARD_LL 也只投递键盘事件，滚轮键永远不会经钩子
// 到达。这里给 MWHEELUP/MWHEELDOWN 分配不与 VK_BACK(0x08) 冲突的保留值，只用于在 vk_to_dirs
// 中保留 cfg 的滚轮绑定；它们不进入 dirs_to_vk，也不会被当作输出键注入。
inline constexpr int kVkMWheelUp = 0x07;
inline constexpr int kVkMWheelDown = 0x0A;

// 键名（cfg 写法："j"、"space"、"MWHEELUP"…，大小写不敏感）-> Win32 VK；未知返回 0。
int key_name_to_vk(std::string_view name) noexcept;

// VK -> 可读名（"J" / "SPACE" / "MWHEELUP" / "VK_0xNN"），供界面显示键位映射表。
std::string vk_name(int vk);

// 该 VK 能否作为键盘输出键：1..254 且非滚轮伪 VK。
bool is_injectable_vk(int vk) noexcept;

// 解析 autoexec.cfg 子集（纯函数，不触盘）：
//   - 以换行或引号外的 ';' 分隔语句；引号外的 "//" 到行尾为注释；支持双引号/单引号字符串；
//   - unbind "key"          解除该键绑定；
//   - bind "key" "+a;+b;"   覆盖该键绑定（动作串可带引号也可不带；多个动作以 ';' 分隔）。
//       动作词表（大小写不敏感，前导 '+' 可省）：forward->F, backward->B, moveleft->L,
//       moveright->R, jump->JUMP；未识别动作忽略，全部未识别/为空则视为解绑；
//   - 其余语句忽略（不支持 alias/exec/toggle 等）。
// 返回的 KeyMap：
//   vk_to_dirs：含滚轮伪 VK；
//   dirs_to_vk：仅收录可注入键盘键；多个键绑定到同一方向集合时取 VK 最小者。
apex::KeyMap parse_autoexec(std::string_view text);

// 从文件读取并解析（UTF-8，可带 BOM）。失败返回空 KeyMap 且 err 非空。
apex::KeyMap load_autoexec(const std::string& path, std::string& err);

// 由「生效方向集合」求「应输出的键集合」：
//   1) 方向集合为空 -> 空集；
//   2) cfg 中存在精确同组键（可注入）-> 只输出该键（例：{F,R} -> 'u'）；
//   3) 否则用可注入的同组键集合做贪心覆盖：每步选「组集合是剩余方向的子集」中组大小最大者，
//      同大小取 VK 最小者，直到覆盖完或无法再覆盖。
//      例：{F,JUMP} -> {'j','o'}（cfg 里 {F,JUMP} 只绑在滚轮上，滚轮不可注入）。
std::set<int> desired_keys(const apex::KeyMap& map, const std::set<apex::Direction>& dirs);

struct StrafeOptions {
    bool enabled = true;
    int transition_ms = config::kTransitionMsDefault;  // 方向切换过渡时长（0 = 关闭，瞬时切换）
    bool lurch_enabled = true;  // 按住 Space 时是否脉冲当前移动方向输出键
    int lurch_down_ms = config::kLurchDownMsDefault;  // 每个 Lurch 脉冲的按下时间（ms）
    int lurch_up_ms = config::kLurchUpMsDefault;      // 相邻脉冲之间的抬起时间（ms）
    bool turbo_jump_enabled = true;    // 按住 Space 时是否连发跳跃（legacy Turbo Jump）
    int turbo_jump_start_delay_ms = config::kTurboJumpStartDelayMsDefault;  // 按下 Space 后先保持 J 的时间（ms）
    int turbo_jump_down_ms = config::kTurboJumpDownMsDefault;  // 连发时 J 每次按下的时间（ms）
    int turbo_jump_up_ms = config::kTurboJumpUpMsDefault;      // 连发时 J 每次抬起的时间（ms）
    std::string log_path;       // 非空：写输入/Lurch/发射日志（测试默认空 = 不写文件）
};

// 供界面「状态」/测试读取的只读快照（一次加锁取得的副本）。
struct StrafeSnapshot {
    bool enabled = true;
    std::set<apex::Direction> directions;  // 最近一次 tick 生效的方向集合（含 JUMP；未启用时为空）
    std::set<int> injected_keys;           // 当前已由控制器注入按下、尚未抬起的输出键
    bool lurch_active = false;             // Space 按住且 Lurch 启用：状态机处于脉冲模式
    bool lurch_phase_down = false;         // 脉冲当前相位：true = 按下移动键，false = 抬起移动键
    bool turbo_jump_active = false;        // Space 按住且 Turbo Jump 启用：状态机处于连发模式
    bool turbo_jump_phase_down = false;    // 连发当前相位：true = 按下跳跃键，false = 抬起跳跃键
    bool transition_active = false;        // 方向集合变化后的过渡计时仍在进行
    std::set<apex::Direction> transition_directions;       // 过渡中的移动方向并集（from ∪ to；未过渡为空）
    std::set<apex::Direction> effective_move_directions;   // 当前生效移动方向（不含 JUMP；过渡并集或稳定集合）
};

// 身法控制器。
// 线程模型：
//   - push_event 任意线程（通常为钩子回调线程）调用，只入队；
//   - tick / run 由单一「身法线程」调用：tick 为非阻塞单步（可注入 now_ms，测试用合成时间戳）；
//     run 循环 tick 直到 request_stop()，退出前尽力抬起本控制器注入的全部输出键；
//   - set_* / snapshot / keymap 可从任意线程调用（内部状态锁）；UI 线程读快照不会被阻塞太久。
// 注意：run() 本身不泵 Windows 消息；KeyboardHook 必须安装在有消息泵的线程（见 hook.hpp）。
class StrafeController {
public:
    StrafeController(apex::KeyMap keymap, output::Backend* backend, StrafeOptions options = {});
    ~StrafeController();

    StrafeController(const StrafeController&) = delete;
    StrafeController& operator=(const StrafeController&) = delete;

    // 替换键位映射（下次 tick 生效；不再需要的已注入键会在该 tick 抬起）。线程安全。
    void set_keymap(apex::KeyMap keymap);
    apex::KeyMap keymap() const;

    // 总开关：禁用时下次 tick 立即抬起全部已注入键；禁用期间仍跟踪物理按键状态，重新启用后即生效。
    void set_enabled(bool enabled);
    bool enabled() const;

    // 投递一个物理按键事件（非阻塞入队，O(1)）。vk<=0 的事件在 tick 中丢弃。
    void push_event(const apex::KeyEvent& ev);

    // 运行期更新节奏参数（来自 UI / config）；越界值按 AppConfig 的同一组区间钳制，下次 tick 生效。
    void set_timing(int transition_ms, int lurch_down_ms, int lurch_up_ms,
                    int turbo_jump_start_delay_ms, int turbo_jump_down_ms, int turbo_jump_up_ms);

    // 处理队列中的全部事件 -> 求方向集合 ->（过渡集合，Lurch/Turbo Jump 相位）-> 求输出键 -> 差分发送。
    // now_ms 用于过渡、Lurch 与 Turbo Jump 计时（steady_clock 毫秒；三者独立）。返回本次是否实际发送了按键。
    bool tick(std::uint64_t now_ms);

    // 工作循环：循环 tick(steady_clock 毫秒) 直到 request_stop()；退出前抬起全部已注入键。
    // 请在独立线程调用（request_stop 可从任意线程调用）。
    void run();
    void request_stop();
    bool stop_requested() const noexcept;

    StrafeSnapshot snapshot() const;

private:
    output::Backend* backend_ = nullptr;
    bool echo_suppression_ = false;
    std::FILE* log_ = nullptr;  // StrafeOptions::log_path 打开的文件（空路径则为 null）

    mutable std::mutex queue_mtx_;
    std::deque<apex::KeyEvent> queue_;

    mutable std::mutex state_mtx_;
    apex::KeyMap keymap_;
    bool enabled_ = true;
    int transition_ms_ = config::kTransitionMsDefault;
    bool lurch_enabled_ = true;
    int lurch_down_ms_ = config::kLurchDownMsDefault;
    int lurch_up_ms_ = config::kLurchUpMsDefault;
    bool turbo_jump_enabled_ = true;
    int turbo_jump_start_delay_ms_ = config::kTurboJumpStartDelayMsDefault;
    int turbo_jump_down_ms_ = config::kTurboJumpDownMsDefault;
    int turbo_jump_up_ms_ = config::kTurboJumpUpMsDefault;
    std::set<int> held_;             // 当前物理按住的全部 vk
    std::set<int> sent_;             // 已注入按下、尚未抬起的 vk
    std::set<apex::Direction> dirs_; // 最近一次 tick 的生效方向
    std::set<apex::Direction> raw_move_dirs_;  // 最近一次 tick 的物理移动方向（F/B/L/R，不含 JUMP）
    bool move_dirs_initialized_ = false;       // 启用后的首个 tick 只建立基准，不启动过渡
    bool transition_active_ = false;
    std::set<apex::Direction> transition_from_dirs_;
    std::set<apex::Direction> transition_to_dirs_;
    std::uint64_t transition_start_ms_ = 0;
    bool lurch_active_ = false;
    bool lurch_phase_down_ = false;
    std::uint64_t lurch_next_ms_ = 0;
    bool turbo_jump_active_ = false;
    bool turbo_jump_phase_down_ = false;
    std::uint64_t turbo_jump_next_ms_ = 0;
    bool ticked_ = false;
    std::uint64_t last_tick_ms_ = 0;

    std::atomic<bool> stop_{false};
    std::mutex run_mtx_;
    std::condition_variable run_cv_;
};

}  // namespace strafe
