# thread_aim_rs —— Apex 瞄准辅助（Rust 第一性原理重写）

本项目是对旧版 C++/Qt 工程 **thread_aim**（见 `legacy/`，内含其完整 git 历史）的第一性原理重写：
用 Rust 从零实现同一条「抓屏 → 推理 → 选目标 → 平滑移动鼠标」管线，保持与旧版一致的
游戏内手感语义，同时消除旧栈中与时序、FFI、UI 线程耦合相关的历史包袱。

- 平台：Windows 10/11 x64（DXGI 桌面 duplicates + DirectML + SendInput/UDP）
- 语言：Rust（2021 edition，MSVC 工具链，rustc 1.101 验证）
- 推理：ONNX Runtime 1.31.0（`ort` 2.0.0-rc.15，**静态链接**；DirectML EP 动态依赖
  `DirectML.dll`，构建时由 `copy-dylibs` 自动复制到可执行文件旁）
- 测试：`cargo test` 29 项（含真实 `Apex.onnx` 的端到端推理测试）
- 旧工程：`legacy/` 是嵌套 git 仓库（保留原历史），外层 `.gitignore` 整体忽略

---

## 1. 第一性原理：这个程序本质上是什么

剥掉所有功能名词，它只是一条**闭环反馈管线**，每个阶段回答一个不可替代的问题：

| 阶段 | 本质问题 | 模块 |
|---|---|---|
| 感知 | 「屏幕中心附近现在长什么样？」——以足够新的帧回答 | `capture.rs` + `frame_pipeline.rs` |
| 门控 | 「现在该不该动鼠标？」——游戏在前台且光标隐藏（即真在玩）才动 | `window.rs` |
| 决策 | 「哪个检测框值得跟？准星该往哪偏多少？」——目标选择 + 误差曲线 | `aim.rs` |
| 执行 | 「怎么把偏移量变成操作系统真实鼠标事件？」——且不能一顿一顿 | `movement.rs` + `output/` |

由此推出四条**不可妥协的设计约束**，全部代码结构由它们导出：

1. **帧永远是「最新帧」语义。** 瞄准是反馈控制：过时的帧比没有帧更糟（过冲、振荡）。
   所以抓屏线程与主循环之间不是队列而是**单槽最新帧缓冲**（`FramePipeline`：
   原子代数号 + 互斥保护的一槽），主循环只取「上次取帧之后产生的第一帧」。
2. **感知、决策、执行三者解耦、各自定频。** 抓屏跟显示器走（DXGI 推送），
   决策跟 `FPS_LIMIT` 走（精确节拍），执行跟操作系统鼠标事件走（2ms tick 细分）。
   三者用无锁/轻锁交接，任何一环变慢不阻塞另外两环。
3. **命令是「全量意图」而非「增量」**（见 §4.3 的序号取消语义）。
4. **所有外部失败都变成可读的中文错误并优雅退出**，而不是未定义行为或静默盲跑。

## 2. 为什么用 Rust 重写

不是为换而换，是旧栈的三个结构性痛点恰好是 Rust 的强项：

- **FFI 边界的安全**：旧版大量裸指针 + COM 手工 `Release` + Qt 对象跨线程。
  Rust 的所有权让「DXGI 帧纹理的生命周期」「Session 的独占借用」（ort 2.0 的
  `Session::run(&mut self)`）在编译期就被检查，而不是靠运行时崩溃发现。
- **并发模型**：三线程 + 条件变量 + 原子状态，旧版靠 Qt 事件循环和手工锁约定；
  Rust 的 `Send`/`Sync` 与 `Mutex`/`Condvar`/`Atomic*` 让数据竞争在编译期归零。
- **可复现构建**：`Cargo.toml` + `Cargo.lock` 锁定全部依赖；onnxruntime 静态链接
  进产物，部署只需一个 exe（外加系统级 `DirectML.dll`，已自动复制）。

Qt GUI 被替换为**命令行 + 1Hz stderr 状态行**（见 §9 差异 (d)(e)）：状态行是 Qt 状态栏的
终端等价物，去掉了 UI 线程对 33ms 节奏的耦合。

## 3. 架构与数据流

```
┌─────────────┐  DXGI duplication   ┌────────────────┐
│ 桌面/游戏    │ ──────────────────▶ │ 抓屏线程        │
└─────────────┘   AcquireNextFrame  │ capture.rs     │
                                    │ 中心裁剪→staging│
                                    └───────┬────────┘
                                            │ publish（单槽，最新帧）
                                            ▼
┌─────────────┐   门控/触发键/后座   ┌────────────────┐
│ 前台窗口+光标│ ──────────────────▶ │ 主循环（主线程） │
└─────────────┘                    │ engine.rs      │
                                   │ 取帧→预处理→推理 │
┌─────────────┐   ONNX/DirectML    │ →选目标→误差曲线 │
│ Apex.onnx   │ ◀─────────────────▶ │ →提交位移       │
└─────────────┘                    └───────┬────────┘
                                           │ submit/cancel（序号取消）
                                           ▼
                                   ┌────────────────┐   SendInput / UDP
                                   │ 移动线程        │ ───────────────▶ 鼠标事件
                                   │ movement.rs    │   （kmNet 后端）
                                   │ 2ms tick 细分   │
                                   └────────────────┘
```

### 3.1 模块清单

| 文件 | 职责 |
|---|---|
| `src/main.rs` | CLI 解析、启动顺序（配置→Ctrl+C→ORT→模型→后端→引擎）、模型路径解析 |
| `src/config.rs` | JSON 配置（SCREAMING_SNAKE_CASE）、默认值、`normalize()` 夹紧、抓取尺寸换算 |
| `src/capture.rs` | D3D11 + DXGI output duplication；中心裁剪（`CopySubresourceRegion` + 源框）；B8G8R8A8 staging；ACCESS_LOST 自动重建 |
| `src/frame_pipeline.rs` | 单槽最新帧缓冲（`AtomicU64` 代数号 + `Mutex<Vec<u8>>`） |
| `src/window.rs` | 前台窗口标题关键字匹配（不区分大小写）+ `GetCursorInfo` 光标隐藏检测 |
| `src/inference.rs` | ort 会话（顺序执行、关内存模式、全图优化）；BGRA→RGB 平面 f32 预处理（同尺寸直通/异尺寸双线性）；输出解析（`[1,5,N]` 与 `[1,N,5]` 两种布局）+ 置信度过滤 + NMS |
| `src/aim.rs` | 候选框构建、目标选择（nearest/largest）、准星找色、后座状态机、每帧位移合成 |
| `src/movement.rs` | 2ms tick 移动线程：全量意图 + 序号取消、最小步长、±100/轴夹紧、失败上报 |
| `src/output/mod.rs` | `MouseBackend` trait 与后端工厂（sendinput / kmnet / hybrid） |
| `src/output/sendinput.rs` | `SendInput` 鼠标移动/按键 |
| `src/output/kmnet.rs` | kmBoxNet UDP 协议：连接握手（等回包 + 1s 超时）、72B 明文/128B XXTEA 加密包、物理键鼠监控端口 |
| `src/keys.rs` | 按键名→VK 码表（完整参考表）与解析 |
| `src/timing.rs` | `timeBeginPeriod(1)` RAII + `wait_until_precise`（`TIMECAPS` 校准的精确等待） |
| `src/engine.rs` | 主循环：门控→触发→后座→横移→FOV→瞄准→提交；1Hz 状态行 |

### 3.2 每帧语义（与旧版 `run_loop` 一致）

1. **门控**：前台窗口标题含关键字 **且** 系统光标隐藏，才允许产生任何鼠标动作；
2. **触发键**按下；若触发键是左键且「中心左键按住/脉冲冷却」未过，本帧不触发
   （避免中心左键与开火互相打断）；
3. **后座**：左键上升沿启动计时；`recoil_down = down × 秒数 × rate/50`；
   旋转压枪（spin）一旦启动**永不复位**——这是旧版行为，原样保留（见 §9 (b)）；
4. **key_strafe**：触发期间按 A/D（异或才生效）→ 水平位移补偿；
5. **有效 FOV**：右键按下且 `FOV_LIMIT_ADS > 0` → 用 ADS 值；
6. 有瞄准意图且**取到新帧** → 推理 → 选目标 → 中心左键判定 + 位移；
   无新帧 → 保持上一帧命令（旧版语义）；
7. 无目标/空闲 → 只保留后座补偿，否则 cancel；松开按住式中心左键；
8. **节拍**：`FPS_LIMIT > 0` → 精确等待到帧截止（落后则追赶）；`= 0` → 不限帧。

### 3.3 移动线程：序号取消与 2ms 细分

主循环每帧提交的是**基于当前误差的全量位移意图**（不是增量）。移动线程：

- 命令带**序号**；新序号到来 → 丢弃上一帧未发完的剩余位移，只执行最新命令
  （叠加旧剩余会造成过冲与帧间振荡）；
- 每 2ms tick 发一个平滑小步：步长夹到 `[MIN_MOVE_PX, 100]`，剩余不足最小步长
  时一次发完（尾步）；整数化后每轴夹紧 ±100；
- `cancel`（空位移）→ 立即停发，不排队。

### 3.4 瞄准数学（`aim.rs`，与旧版同式）

- 误差 `x`（检测框瞄准点 → 准星，屏幕像素）先过**死区**（2.5px）；
- 增益曲线 `move = x/(x+c) · a`：`c = AIM_CURVE_C`（误差为 c 时移动量恰为 a 的一半），
  `a = AIM_MAX_MOVE`（中心左键跟随时用 `CENTER_CLICK_AIM_MAX_MOVE`）；
- 屏幕像素 → Apex 鼠标单位的换算 `mupp` 由 `GAME_FOV`、`GAME_SENSITIVITY`、
  屏幕分辨率与 4:3 垂直 FOV 公式推出；
- 后座下压与旋转压枪的位移**叠加**在瞄准位移之上。

## 4. 构建

前提：

- Rust（stable-x86_64-pc-windows-msvc，rustup 默认即可；1.101 验证）；
- Visual Studio C++ 生成工具（ort-sys 的 MSVC 链接所需）；
- 显卡驱动支持 DirectML（没有也行：`EXECUTION_PROVIDER=auto` 自动回退 CPU，见 §8）。

```powershell
cargo build --release
# 产物：target/release/thread_aim_rs.exe（命令行）与 thread_aim_gui.exe（图形控制台，见 §5.1）；
# onnxruntime 静态链接在 exe 内；DirectML.dll 由 copy-dylibs 自动复制到 exe 旁，缺一不可分发）
```

首次生成配置：

```powershell
target\release\thread_aim_rs.exe --init-config _config.json
```

## 5. 运行

```powershell
thread_aim_rs [CONFIG] [--run-for SECONDS] [--init-config PATH]
```

- `CONFIG`：缺省为 **exe 同目录**的 `_config.json`；文件不存在时使用内建默认值并提示
  （JSON 语法错误才是致命错误）；
- `--run-for SECONDS`：跑 N 秒后退出（调试/验证）；
- `--help`：用法。

相对 `MODEL_PATH` 按**配置文件所在目录**解析（旧版按 exe 目录；配置放 exe 目录时等价，
见 §9 (f)）。启动顺序：配置 → Ctrl+C 处理 → ORT 环境 → 模型 → 输出后端 → 引擎；
任何一步失败都打印中文错误并以退出码 1 结束。

运行中每秒向 stderr 输出一行状态（Qt 状态栏的终端等价物）：

```
[status] fps=59.0 capture=0.61ms pre/run/post=0.0/0.0/0.0ms move=(0,0) targets=0 crosshair=(0,0) recoil_y=0.00 backend=SendInput ep=DirectML
```

无头验证（不需要游戏在前台；本仓库的 `_test_config.json` 即此用途）：

```powershell
target\debug\thread_aim_rs.exe _test_config.json --run-for 4
```

### 5.1 图形控制台（thread_aim_gui）

双击 `thread_aim_gui.exe`（或 `cargo run --bin thread_aim_gui`）打开 egui 控制台，
配置读取与命令行完全同源（exe 同目录 `_config.json`），适合不想碰终端的场合：

![GUI 控制台运行中截图](docs/gui.png)

- **左栏**：模型路径（相对配置目录解析；「浏览…」弹出文件选择框，换模型后点
  「应用并重启」即重载模型）、执行提供程序、模型类型、输入预处理、输出后端与
  kmNet 参数；「应用并重启」= 保存配置 + 停旧引擎 + 起新引擎；「保存配置」只落盘；
- **中栏**：全部 `_config.json` 字段的表单（数字框可拖可键入、布尔为勾选框、
  枚举为下拉框），按 §6 的分组排布；
- **顶栏**：启动/停止按钮 + 1Hz 实时状态（fps、抓屏/推理耗时、目标数、门控原因等，
  与 §5 的 `[status]` 行同源）；底部条显示启动错误（中文）或操作通知；
- 引擎跑在独立线程，GUI 线程只读共享状态快照，停/起不卡界面；
- 自动化钩子：环境变量 `THREAD_AIM_AUTOSTART=1` → 启动即开始引擎（无人值守验证用）。

换模型流程：左栏 MODEL_PATH 填新文件名（或「浏览…」选择）→ 「应用并重启」→
顶栏出现「已启动：model_size=… ep=…」通知即成功；失败则底部红条给出中文原因。

## 6. 配置参考

所有键为 SCREAMING_SNAKE_CASE；缺省键用内建默认值；`normalize()` 对越界值夹紧并警告。
完整样例见 `config.example.json`。

### 模型与执行

| 键 | 默认 | 说明 |
|---|---|---|
| `MODEL_PATH` | `legacy/lib/Apex.onnx` | 模型路径；相对路径按配置文件目录解析，必须存在 |
| `MODEL_TYPE` | `v8` | 保留字段（旧版透传；本版不参与逻辑，见 §10） |
| `EXECUTION_PROVIDER` | `auto` | `auto`/`directml`/`cpu`；auto = 有 DirectML EP 用之，否则回退 CPU 并警告 |
| `INPUT_255` | `false` | true = 预处理输出 0..255 而非 0..1（按模型要求） |
| `OUTPUT_INDEX` | `0` | 显示器索引（0 = 主显示器） |
| `DML_DEVICE_ID` | `0` | DirectML 适配器 id |

### 屏幕、抓屏与频率

| 键 | 默认 | 说明 |
|---|---|---|
| `SCREEN_X` / `SCREEN_Y` | 2560 / 1440 | 逻辑屏幕尺寸（中心裁剪的基准；实际帧尺寸以 DXGI 为准并夹紧） |
| `GRAB_SIZE_SCALE` | 1.0 | 抓屏边长 = model_size × 倍率；倍率归一化到 {0.75, 1, 1.5, 2}（最近邻） |
| `FPS_LIMIT` | 80 | 主循环帧率上限；0 = 不限帧 |

### 目标选择与检测过滤

| 键 | 默认 | 说明 |
|---|---|---|
| `TARGET` | 0 | 过滤的类别 id |
| `POST_X` / `POST_Y` | 0.5 / 0.28 | 检测框内瞄准点比例（默认打头线附近） |
| `IOU_T` | 0.48 | NMS 的 IoU 阈值 |
| `CONF_T` | 0.2 | 置信度阈值（**严格大于**才保留，与旧版一致） |
| `FOV_LIMIT` | 160 | 目标与准星距离上限（px）；0 = 不限 |
| `FOV_LIMIT_ADS` | 80 | 右键（ADS）时的上限；0 = 沿用 `FOV_LIMIT` |
| `TARGET_SELECT` | `nearest` | `nearest`（框心离准星最近）/ `largest`（框面积最大） |

### 瞄准输出

| 键 | 默认 | 说明 |
|---|---|---|
| `GAME_SENSITIVITY` | 1.2 | 游戏灵敏度（参与 mupp 换算） |
| `GAME_FOV` | 106 | 游戏 FOV（参与 mupp 换算） |
| `AIM_MAX_MOVE` | 24 | 每帧每轴最大移动量（屏幕像素），曲线渐近值 a |
| `AIM_CURVE_C` | 96 | 曲线常数 c：误差 = c 时移动量为 a 的一半 |
| `CENTER_CLICK_AIM_MAX_MOVE` | 6 | 中心左键跟随的独立 a；0 = 沿用 `AIM_MAX_MOVE` |
| `MIN_MOVE_PX` | 1 | 移动线程每 tick 最小步长（px） |
| `Y_MOVEMENT_SCALE` | 1 | 垂直位移缩放 |

### 后座与横移

| 键 | 默认 | 说明 |
|---|---|---|
| `RECOIL_MANUAL_RATE` | 20 | 单下压频率（次/秒），兼作旋转压枪每秒圈数 |
| `RECOIL_MANUAL_DOWN` | 0.16 | 单下压幅度基数 |
| `RECOIL_SPIN_ENABLED` | `true` | 旋转压枪开关 |
| `RECOIL_SPIN_RADIUS_PX` | 1 | 旋转半径（px） |
| `RECOIL_SPIN_COUNTERCLOCKWISE` | `true` | 旋转方向 |
| `KEY_STRAFE_MOUSE_ENABLED` | `true` | 触发期间 A/D → 鼠标横移补偿 |
| `KEY_STRAFE_MOUSE_MOVE_PX` | 5 | 横移补偿步长（px） |

### 触发键与窗口

| 键 | 默认 | 说明 |
|---|---|---|
| `TRIGGER_BUTTON` | `left` | 主瞄准触发键：`left`/`right`/`side1`/`side2`/`none` |
| `TRIGGER_BUTTON1` | `side2` | 中心左键（跟随瞄准）触发键 |
| `CENTER_CLICK_HOLD_MS` | 0 | 中心左键按住时长（0 = 脉冲式） |
| `CENTER_CLICK_WIDTH_PERCENT` | 80 | 中心左键命中的框宽百分比 |
| `CENTER_CLICK_AIM_ENABLED` | `true` | 中心左键跟随总开关 |
| `FOREGROUND_WINDOW_KEYWORD` | `Apex` | 前台窗口标题关键字（不区分大小写）；空 = 不限制 |

### 准星找色

| 键 | 默认 | 说明 |
|---|---|---|
| `CROSSHAIR_COLOR_ENABLED` | `false` | 用找色代替「屏幕中心」作为准星位置 |
| `CROSSHAIR_COLOR_R/G/B` | 0/255/0 | 目标颜色 |
| `CROSSHAIR_COLOR_TOLERANCE` | 40 | 颜色容差 |
| `CROSSHAIR_SEARCH_RADIUS` | 80 | 搜索半径（px） |

### 输出后端

| 键 | 默认 | 说明 |
|---|---|---|
| `OUTPUT_BACKEND` | `kmnet` | `sendinput` / `kmnet` / `hybrid` |
| `KMNET_IP` | `192.168.2.188` | kmBox IP |
| `KMNET_PORT` | `4240` | kmBox 命令端口 |
| `KMNET_MAC` | `B1D97019` | kmBox MAC（握手用） |
| `KMNET_ENCRYPTED` | `false` | true = XXTEA 加密包（128B） |
| `KMNET_MONITOR_PORT` | 0 | 物理键鼠监控端口；0 = 运行时随机 1000..=3000 |

## 7. 模型与推理

- **输入**：`[1, 3, N, N]` float（N 自动探测：4 维、第 1 维 = 3、第 2 = 第 3 维 > 0，
  与旧版校验一致；Apex.onnx 的 N = 640）。
- **预处理**：BGRA → RGB 三平面 f32。抓屏边长 = 模型边长时**直通**（只换布局）；
  不等时双线性采样（f32 权重）。`INPUT_255=true` 时输出 0..255。
- **输出**：支持 `[1, 5, N]`（属性主序）与 `[1, N, 5]`（框主序）两种布局；
  每框 `(cx, cy, w, h, conf)` → `x1=cx−w/2, y1=cy−h/2, x2=cx+w/2, y2=cy+h/2`；
  `conf > CONF_T` **严格**过滤（旧版语义）→ 按分数降序 → NMS（`IOU_T`）。
- **会话参数**（与旧版一致）：顺序执行 + 关闭内存模式 + 全图优化；
  DirectML EP 不可用时 auto 回退 CPU 并警告。
- **部署**：onnxruntime 静态链接进 exe；`DirectML.dll` 必须在 exe 旁
  （`cargo build` 自动复制；手工分发时一并带走）。

## 8. 与旧版的差异（有意为之）

| # | 差异 | 理由 |
|---|---|---|
| (a) | 抓屏帧 = 抓取尺寸，缩放交给 CPU 双线性预处理 | 旧版在 GPU 上缩放后坐标换算按 1/scale 补偿，`GRAB_SIZE_SCALE≠1` 时存在过移动 bug；本版坐标缩放统一为 `grab_size/model_size`，语义更直白 |
| (b) | 旋转压枪（spin）启动后永不复位 | 旧版行为原样保留（疑似 quirk，但手感依赖它） |
| (c) | kmNet 握手要求回包 + 每命令 1s 超时 | 旧版发完即忘；局域网内等回包更可靠，超时可诊断 |
| (d) | CLI 取代 Qt GUI | 去掉 UI 线程与事件循环对主节奏的耦合；配置即 JSON |
| (e) | 1Hz stderr 状态行取代 Qt 状态栏（33ms 刷新） | 同上；状态行信息密度足够诊断 |
| (f) | 相对 `MODEL_PATH` 按配置目录解析 | 旧版按 exe 目录；配置与模型同置一处时两者等价，按配置目录对「 portable 目录」更直观 |
| (g) | DirectML 不可用时 auto → CPU 并警告 | 旧版直接失败；回退保证无独显机器可跑 |
| (h) | 抓屏错误每帧轮询、立即退出 | 旧版要等线程 join 后才重抛，期间「盲跑」；本版出错即停 |
| (i) | 无预览窗口 | 见 §9 |

## 9. v1 未实现（旧版存在、本版暂缺）

Qt 预览窗口、卡密（trial）系统、双机 JPEG-UDP 视频流（`DLF1` 协议）、StrafeHelper
独立进程、`MODEL_TYPE` 透传逻辑、kmNet 的键盘/遮罩/LCD/轨迹命令、`target_score_radius`。
这些都不影响核心瞄准闭环；需要时按 §3 的模块边界逐个补。

## 10. 测试

```powershell
cargo test          # 29 项，约 1 秒（含真实模型端到端测试）
```

覆盖：

- **配置**：默认值、缺失文件回退、`normalize()` 夹紧、抓取尺寸换算、倍率归一化（最近邻）；
- **按键表**：全部名称语法 → VK 码；
- **帧管线**：发布/取帧代数号语义、最新帧覆盖；
- **移动控制**：最小步长、尾步、序号取消、±100 夹紧、失败上报；
- **瞄准**：死区、增益曲线端点（x=0 → 0；x=c → a/2；x→∞ → a）、目标选择、
  mupp 换算、后座状态机（含 spin 不复位 quirk）、中心左键命中带；
- **推理**：两种输出布局解析、严格置信度过滤、NMS、IoU、双线性预处理（均匀区域）、
  **真实 `Apex.onnx` 端到端**（preprocess → session.run → postprocess；模型缺失时自动跳过）；
- **kmNet**：MAC 解析、XXTEA 加解密互逆（镜像解密——legacy 加密的最后一步用
  `key[3^e]`，标准 XXTEA 解密不能直接还原，测试按加密运算顺序逐项求逆）；
- **抓屏**：结构体布局断言。

未覆盖（需要硬件/交互）：kmBox 实机 UDP 往返、游戏内手感、DXGI 多显示器热插拔。

## 11. 项目结构

```
├── Cargo.toml / Cargo.lock    # 依赖锁定（ort 2.0.0-rc.15 + directml、windows 0.61、ctrlc、serde）
├── config.example.json        # 调校样例
├── _test_config.json          # 无头验证配置（sendinput + Apex.onnx）
├── docs/
│   └── gui.png                # GUI 控制台运行截图
├── src/
│   ├── lib.rs                 # 库入口（模块导出，供 CLI 与 GUI 共用）
│   ├── main.rs                # CLI 入口与启动顺序
│   ├── gui_main.rs            # egui 图形控制台（eframe + rfd）
│   ├── config.rs              # 配置加载/默认值/夹紧
│   ├── keys.rs                # 按键名 → VK
│   ├── timing.rs              # 计时器分辨率与精确等待
│   ├── frame_pipeline.rs      # 单槽最新帧缓冲
│   ├── capture.rs             # DXGI duplication 抓屏
│   ├── window.rs              # 前台/光标门控
│   ├── inference.rs           # ONNX 会话与预处理/后处理
│   ├── aim.rs                 # 目标选择与位移合成
│   ├── movement.rs            # 2ms tick 移动线程
│   ├── engine.rs              # 主循环
│   └── output/                # SendInput / kmNet / hybrid
├── legacy/                    # 旧 C++/Qt 工程（嵌套 git 仓库，外层忽略）
│   ├── lib/Apex.onnx          # 默认模型
│   └── ...
└── README.md
```

## 12. 已知限制

- 仅 Windows（DXGI/SendInput/Win32 定时器）；
- `ORT_ENABLE_ALL` 之外的 ORT 编译选项未暴露；
- kmNet 后端未经实机验证（协议为旧版逐字移植 + 单元测试；硬件可用后优先回归）；
- 卡密/预览等 v1 缺席项见 §9。