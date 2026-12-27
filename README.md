# thread_aim —— Apex 瞄准 + 身法辅助（单程序，Rust）

截图 → ONNX 推理 → 选靶/吸附 → kmBoxNet 或 SendInput 鼠标输出；
WH_KEYBOARD_LL 物理按键 → SOCD / Lurch / 连跳 → 同一后端发键。
一个 exe、一个窗口调参、一个引擎线程。

## 1. 架构

```
capture (DXGI 抓屏, 最新帧)          hook (WH_KEYBOARD_LL, 物理按键按下顺序)
        │                                  │
        ▼                                  ▼
inference (ONNX / DirectML)             strafe (SOCD + Lurch + 连跳)
        │                                  │
        ▼                                  ▼
aim (选靶 + 吸附曲线)                  差分：松旧键 + 按新键同批
        │                                  │
        └────────────┬─────────────────────┘
                     ▼
        output (sendinput | kmnet)：鼠标位移 + 键盘按键
```

- **单线程引擎**：一个循环里做抓屏→推理→瞄准→身法，按 `FPS_LIMIT` 限速；
  没有独立移动线程、没有帧管线、没有平滑队列——代码越少越不容易错。
- **门控**：前台窗口标题含 `FOREGROUND_WINDOW_KEYWORD` 且触发键按住才输出位移。
- **键鼠共用后端**：`OUTPUT_BACKEND = sendinput | kmnet`，鼠标与身法按键同一选择。
  - sendinput：扫描码 SendInput（游戏兼容性好，无硬件要求）；
  - kmnet：kmBoxNet UDP（官方协议逐字移植：72B 明文 / 128B XXTEA、键盘
    `cmd_keyboard_all` 全量状态包、物理键鼠 monitor）。

## 2. 模块

| 文件 | 职责 |
| --- | --- |
| `src/main.rs` | 单窗口 egui 控制台 + 托盘（最小化隐藏/右键恢复）+ 引擎接线 |
| `src/engine.rs` | 引擎主循环：门控、抓屏、推理、瞄准、身法、限速、状态 |
| `src/aim.rs` | 候选框→瞄准点、选靶（最近/最大）、吸附曲线、Apex 鼠标换算 |
| `src/capture.rs` | DXGI 桌面复制抓屏（BGRA） |
| `src/inference.rs` | ONNX 会话（DirectML/CPU）、预处理/后处理 |
| `src/hook.rs` | WH_KEYBOARD_LL 钩子：物理按键按下顺序（跳过注入事件） |
| `src/strafe.rs` | autoexec.cfg 解析、SOCD、Lurch、连跳、输出差分 |
| `src/output/` | 后端 trait + sendinput / kmnet 实现 |
| `src/keys.rs` | 键名 → VK、鼠标按钮 → VK/位 |
| `src/config.rs` | `_config.json` 读写 + 一处夹紧/校验 |

## 3. 身法辅助（参照 Dragonw233/StrafeHelper，实现精简）

- **方向键来源**：`STRAFE_CFG_PATH`（默认 exe 旁 `autoexec.cfg`）解析
  `bind "o" "+forward"` 风格绑定 → 4 单 + 4 对角 + 跳跃共 9 个键；
  解析失败回退内建默认映射（W=O S=P A=K D=L，对角 Y/U/I/H，跳跃 J）。
- **SOCD（Snap Tap）**：同组相反键（W/S、A/D）同时按住时只输出最后按下的
  （钩子记录按下顺序）；`STRAFE_SNAPTAP = false` 时两者都输出。
- **Lurch**：按住 `STRAFE_LURCH_TRIGGER` 期间按 down/gap 毫秒周期松开-按下
  当前方向键（连发变向）。
- **连跳**：按住 `STRAFE_TURBO_JUMP_KEY` 期间按周期脉冲 cfg 绑定的跳跃键。
- **变向优雅度**：每 tick 对输出键集合做差分——松开旧键与按下新键在同一个
  事件批次里完成，无重叠、无额外间隙；对角优先用 cfg 的单键而非两键组合。

## 4. 构建与运行

```powershell
cargo build --release
# 产物 target/release/thread_aim.exe（DirectML.dll 与模型放 exe 旁或改 MODEL_PATH）
cargo test --release --lib
```

运行 `thread_aim.exe`：顶栏启动/停止/保存配置/应用并重启；主体单列滚动分区
（瞄准 / 身法 / 系统）。最小化隐藏至托盘，托盘右键恢复或退出。
参数即时生效于引擎（每 tick 读取共享配置）；模型与后端在「启动」时重建。

## 5. 配置（exe 旁 `_config.json`，缺失用内建默认）

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `MODEL_PATH` | `legacy/lib/Apex.onnx` | ONNX 模型（相对 exe 目录） |
| `EXECUTION_PROVIDER` | `auto` | auto / directml / cpu |
| `INPUT_255` | false | 输入 0-255 原值 |
| `DML_DEVICE_ID` / `OUTPUT_INDEX` | 0 | DirectML 设备 / DXGI 输出索引 |
| `FPS_LIMIT` | 80 | 主循环帧率上限；0 不限 |
| `SCREEN_X` / `SCREEN_Y` | 2560 / 1440 | 屏幕分辨率（换算用） |
| `GRAB_SIZE_SCALE` | 1.0 | 抓屏 = 模型尺寸 × 倍率（0.75/1/1.5/2） |
| `TARGET` | 0 | 目标类别 |
| `POST_X` / `POST_Y` | 0.5 / 0.28 | 框内瞄准点比例 |
| `IOU_T` / `CONF_T` | 0.48 / 0.2 | NMS IoU / 置信度阈值 |
| `FOV_LIMIT` / `FOV_LIMIT_ADS` | 160 / 80 | 吸附距离上限（ADS 时后者） |
| `TARGET_SELECT` | nearest | nearest / largest |
| `GAME_SENSITIVITY` / `GAME_FOV` | 1.2 / 106 | 游戏灵敏度 / FOV |
| `AIM_STICK_MAX` / `AIM_STICK_RANGE` | 24 / 96 | 吸附强度 / 范围 |
| `Y_MOVEMENT_SCALE` | 1.0 | Y 轴比例 |
| `TRIGGER_BUTTON` / `TRIGGER_BUTTON1` | left / side2 | 主触发 / 中心跟随触发 |
| `CENTER_FOLLOW_WIDTH_PERCENT` | 80 | 中心带宽度（%） |
| `FOREGROUND_WINDOW_KEYWORD` | Apex | 前台窗口标题关键字；空不限制 |
| `OUTPUT_BACKEND` | kmnet | sendinput / kmnet |
| `KMNET_IP` / `KMNET_PORT` / `KMNET_MAC` | 192.168.2.188 / 4240 / B1D97019 | kmBox 连接 |
| `KMNET_ENCRYPTED` | false | XXTEA 加密包 |
| `STRAFE_ENABLED` | true | 身法总开关 |
| `STRAFE_CFG_PATH` | autoexec.cfg | 游戏侧绑定文件 |
| `STRAFE_SNAPTAP` | true | SOCD 后输入优先 |
| `STRAFE_LURCH_ENABLED` / `_TRIGGER` / `_DOWN_MS` / `_GAP_MS` | true / Space / 10 / 5 | Lurch |
| `STRAFE_TURBO_JUMP_ENABLED` / `_KEY` / `_DOWN_MS` / `_GAP_MS` | true / Space / 5 / 10 | 连跳 |

## 6. 测试与限制

- `cargo test --release --lib`：配置往返/夹紧、cfg 解析、吸附数学、kmnet
  协议（MAC/XXTEA/包布局）、抓屏布局、引擎无头冒烟等 29 项。
- 未实机验证：kmBox UDP 往返、游戏内手感、DXGI 多显示器热插拔。
- 相对旧版有意删除：Qt 双程序、卡密、视频流、移动平滑线程、trail/横移补偿、
  超扫/微调等——单程序 + 单线程 + 共享配置已覆盖日常调参需求。