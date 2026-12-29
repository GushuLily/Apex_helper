# apex_helper

**面向动作射击游戏的实时视觉感知与低延迟控制输出管线**<br>
C++20 · Win32 / D3D11 / D3D12 · DirectML · ONNX Runtime · YOLO26m · Dear ImGui

<p>
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white">
  <img alt="Windows x64" src="https://img.shields.io/badge/Windows-x64-0078D4?logo=windows&logoColor=white">
  <img alt="DirectML" src="https://img.shields.io/badge/DirectML-1.15.4-0078D4">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-1.24.4-005CED?logo=onnx&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-98%2F98-brightgreen">
</p>

`apex_helper` 以 Apex Legends 画面为验证场景，把「DXGI 捕获 → D3D11 GPU 预处理 → 共享缓冲零拷贝 → DirectML 推理 → 多类别选靶 → 比例控制 → 硬件输入注入」做成一条可观测、可回退的毫秒级闭环。项目的重点是**超高速实时 YOLO 推理架构**：用分段计时与消融数据说明每一步优化的收益，并保留完整的回退路径。

本机实测：实机对局单帧推理 **4.00 ms**（FP16；FP32 为 11.17 ms），GPU 空载 **3.08 ms**（FP32 为 6.29 ms）；`target_fps = 240` 下引擎稳态 **238.3 FPS**（静态窗口验证）；零拷贝路径 `copy / Map / memcpy = 0`。

> 用途说明：本项目用于计算机视觉、实时推理与低延迟输入管线的技术研究；请遵守游戏服务条款和当地法律法规。

## 特性亮点

- **单帧 4 ms 级的 YOLO26m-416 推理**：默认 FP16 模型（约 39 MiB）并保留 FP32 自动回退（约 78 MiB）；DirectML 会话启用 CPU-sync spinning 与高优先级队列。受控回放 6.29 → 3.08 ms（**2.04×**），实机对局 11.17 → 4.00 ms（**2.79×**）。
- **零拷贝 GPU 输入**：DXGI 桌面纹理直接作 D3D11 compute 输入，完成中心 ROI 裁切、letterbox 与归一化后写入 3 槽共享结构化缓冲，再由同适配器 D3D12/DML1 直接绑定为模型输入；全程无 staging Map、CPU 拷贝、CPU 预处理与上传。不可用时自动回退 staging/CPU 路径。
- **自适应 ROI 与旧帧复用**：检测区为居中正方形，边长直接等于参数 `roi_side_px`（100–1152 px，不强制 32 对齐；100 就是 100×100）。随包 `roi_side_px=416` → 416×416，仅占 2560×1440 整屏 **1/21** 像素。吸附半径由边长派生：`margin=min(96, roi/6)`，`aim_radius=clamp(roi/2−margin, 40, roi/2)`（416 → 139 px）。旧配置的 `fov_radius_px` 自动迁移（旧 100 → 416），检测区域不变。抓屏以 20 ms 为等待上限阻塞等新帧；无新帧时立即复用上一帧，不让推理循环空等。
- **可调帧预算**：`target_fps` 范围 30–500（默认 240），每轮预算 `1000 / target_fps` ms；高分辨率可等待定时器负责补齐，超出预算不追帧。
- **多类别检测与稳定选靶**：解析 ONNX 元数据类别表（敌人 / 队友 / 倒地 / 装置）；按 敌人 → 倒地 的类别优先级选靶；端到端输出只做 IoU ≥ 0.65 的同类重复框清理；候选目标带时间滞回。
- **比例控制瞄准 + 输入时序编排**：只有 4 个行为参数，步长按剩余误差收敛、0.75 px 死区、永不越过目标；物理键经 kmBoxNet 转为硬件 HID 注入，支持方向过渡、移动脉冲（Lurch）与高频跳跃节拍（Turbo Jump）；SendInput 备用。
- **可观测与可交付**：`ai_timing.log` v4 分段日志与状态页（含 DPI awareness / dpi_scale / 客户区诊断、选中窗口的标题/类名/进程/样式/矩形与窗口模式）；逐像素 Alpha 的 ImGui 叠加层（UI 渲染上限 60 FPS，按当前显示器工作区 clamp/等比收缩，处理 WM_DPICHANGED）；exe 清单合并 `requireAdministrator` UAC 与 PerMonitorV2 DPI 感知；`make_dist.ps1` 生成自包含分发包并自检依赖；Release **98 / 98** 用例、**29,613** 断言通过。
- **游戏窗口精准识别**：按进程名 `r5apex.exe`（含 `r5apex_dx12.exe` / `r5apex_dx11.exe`）优先选择游戏主窗口，标题/类名子串仅作回退；排除 helper 自身窗口、工具窗口、owner 弹出层与最小化窗口；周期重扫可在“先开助手、后开游戏”或窗口切换时自动改抓正确窗口。每次选择把全部可见顶层窗口写入 `<exe 目录>/_scratch/window_probe.log`（可用 `APEX_WINDOW_PROBE_PATH` 覆盖），状态页/`ai_timing.log` 同步显示选中窗口的 `exe/title/class/style/win/client/dpi/match`。修复窗口化/全屏下误选浏览器、EA app 等 “Apex” 标题窗口导致的 ROI 中心偏移与坐标不准。

## 架构：采集与推理解耦，稳态 4.18 ms 一轮

```text
[抓屏线程] 与推理并行，144 Hz 供帧
  DXGI Desktop Duplication ── 等新帧 ≈5–6 ms（20 ms 上限，帧到即返回）
        │ 帧纹理（D3D11 SRV）
        ▼
  D3D11 Compute ── 中心 ROI 裁切 + letterbox + 归一化 ≈0.5–1.4 ms
        │ 写入共享结构化缓冲（3 槽：Free / Ready / InUse）
        ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 只传槽位索引；D3D12 / DML1 直接绑定（copy / Map / memcpy = 0） │
  └──────────────────────────────────────────────────────────────┘
        │
[推理 / 控制线程] target_fps = 240 → 每轮预算 4.17 ms
        ▼
  YOLO26m-416 FP16 Session::Run ── ≈3.08 ms（GPU 空载）/ ≈4.00 ms（实机对局）
        │ [1,300,6] 端到端输出
        ▼
  解码 ≈0.01 ms → 置信度 / 重复框清理 ≈0.001 ms → 类别选靶 + 时间滞回
        │
        ▼
  比例控制（4 参数，死区 0.75 px）≈0.001 ms → dx, dy
        │
        ▼
  kmBoxNet（UDP）→ USB HID 硬件注入；不可用时 SendInput 备用
  预算内补 pace ≈1.33 ms；无新帧立即复用上一帧（wait ≈ 0）
```

**预算怎么花**：`target_fps = 240` 时实测 `interval = 4.18 ms ≈ run 2.83 + pace 1.33 + 解码/后处理/瞄准/其他 ≈ 0.02`，对应 238.3 FPS。抓屏线程约 6.94 ms 产出 1 个新帧（等新帧 6.42 + GPU 预处理 0.52），推理一轮只需 2.83 ms，因此每 239 轮约有 94–95 轮复用旧帧；live harness 不设节拍时跑到 355 FPS，复用占比 59.5%（供帧 144 Hz、目标 355 FPS 时的理论值约 59%）。

**为什么这样切**：

- **最新帧语义**：抓屏线程只写 Free/Ready 槽，不覆盖正在复用或推理的 InUse 槽；新帧到达才切换。旧帧只用于「本轮没有新帧」的空档，帧龄均值 4.12 ms（live harness）。
- **零拷贝是数据路径优化，不只是少一次拷贝**：CPU 预处理从 1.0–1.2 ms/帧降到 0，GPU compute 的 0.5–1.4 ms 与推理线程重叠；`copy / Map / memcpy` 三个分段均为 0。
- **每个阶段可计时**：`frame_wait / gpu_copy / map_wait / memcpy / gpu_preprocess / run / decode / post / aim / pace` 逐段输出到日志与状态页，便于解释性能数字来自哪里。

## 性能实测

**环境**：测试机 Windows 10 Pro x64（build 26300）；NVIDIA GeForce RTX 4060 8 GB；2560×1440 @ 144 Hz；Release x64；ONNX Runtime 1.24.4（DirectML EP）+ DirectML 1.15.4；YOLO26m-416（4 类）。实机对局使用零拷贝路径与 416×416 检测区；受控回放为 30 帧真实对局画面素材（352×352，不含抓屏）的 GPU 空载循环。对局数据在 Apex Legends 实机对局中采集（V1.4，推理循环仍需等新帧）。

| 场景 | 模型 / 精度 | 均值 | 中位 / P95 | 样本 | 相对 FP32 |
| --- | --- | ---: | ---: | --- | ---: |
| 受控回放（GPU 空载） | 26m-416 FP32 | 6.29 ms | — | 30 帧画面循环 | 1.00× |
| 受控回放（GPU 空载） | 26m-416 FP16（含会话调优） | **3.08 ms** | — | 30 帧循环；同帧基准 247 FPS | **2.04×** |
| 实机对局 + 零拷贝 | 26m-416 FP32 | 11.17 ms | 10.85 / 14.79 ms | 710 帧 / 8 s | 1.00× |
| 实机对局 + 零拷贝 | 26m-416 FP16 | **4.00 ms** | 3.22 / 7.33 ms | 1152 帧 / 12 s | **2.79×** |

端到端吞吐：

| 场景 | 配置 | 循环吞吐 | 关键分段 |
| --- | --- | ---: | --- |
| 实机对局（V1.4，单模型循环） | FP16 + 零拷贝，循环等新帧 | 96.0 FPS（1152 帧 / 12 s） | `run` 4.00 ms；抓屏供帧约 10.3 ms/帧，为此时瓶颈 |
| 引擎稳态（V1.5，静态 Apex 标题窗口） | FP16 + 零拷贝 + 旧帧复用，`target_fps=240` | **238.3 FPS** | `interval` 4.18 ms = run 2.83 + pace 1.33 + 其他 ≈0.02；`wait≈0` |
| live harness（V1.5，静态窗口，无节拍） | FP16 + 零拷贝 + 旧帧复用 | 355.1 FPS（2131 帧 / 6 s） | 复用 59.5%，帧龄均值 4.12 ms，`run` 2.80 ms；FP32 对照 157.7 FPS |

- **V1.5 验证口径**：复用/节拍数据来自标题含 `Apex` 的**静态窗口**（2048×1152@144Hz 显示、1230×851 客户区），走真实 DXGI 零拷贝链路，但**不是实机对局复测**。复用不改变 `run` 分段；它让循环按 `target_fps` 运行，同时提高 GPU 占用。对局中若游戏帧率或延迟变差，建议把 `target_fps` 设为 120–144。
- **历史节点参考**：26s-320 / Debug / staging / 352×352 ROI 阶段，整循环均值 130.6 FPS、轻载峰值 176.3 FPS（70 个 1 s 窗口）。该数据用于观察中心 ROI 的端到端效果，不代表最终架构成绩。
- **FP16 数值一致性**：430 帧同帧对照（FP32 vs FP16，置信度 0.35）召回 **99.77%**（434 / 435），匹配框 IoU 均值 0.997、最小 0.994，类别差异 0，框中心最大偏移 0.06 px；0.5 阈值以上 100% 匹配。唯一漏检来自一个框的分数跨在 0.35 边界（分数差 0.046）。
- **界面与推理独立**：叠加层渲染上限 60 FPS，与「推理 FPS」分开统计；推理循环不按显示器刷新率对齐。

## 技术挑战与解决方案

1. **硬件注入收到的是 HID usage，不是 Win32 VK。** kmBox SDK 的键盘接口按 USB HID Keyboard/Keypad usage 解释键码：`A` 的 VK 是 `0x41`、HID usage 是 `0x04`；`P` 的 VK `0x50` 在 HID 中对应 LeftArrow。直接把 VK 传给 SDK 会触发与预期不符的按键。解决：维护覆盖字母、数字、小键盘、F1–F24、编辑键、修饰键与鼠标键的 VK → HID usage 映射表，并由单元测试逐项校验。同时处理 kmBox 注入键以「真实 HID」身份回显的问题：忽略「自己注入按下且物理键未按住」的事件，避免自激循环；SendInput 路径则过滤 `LLKHF_INJECTED`。
2. **1 ms 短轮询会漏掉约 25% 的帧。** `AcquireNextFrame(1 ms)` 的超时边界与 DWM 呈现时机错位，实测漏帧约 25%；放宽到 2 ms 仍漏约 1.5%。改为 20 ms 等待上限后不再漏帧，且帧到达即返回，不按显示器刷新率对齐。
3. **`Sleep(1 ms)` 的 15.6 ms 粒度让 240 FPS 目标只跑出 63.6 FPS。** 复用旧帧后推理循环不再受供帧节奏牵制，补齐预算的普通 `Sleep(1ms)` 却受系统计时器粒度影响：实测 `pace` 12.20 ms、`interval` 15.69 ms、`ai_fps` 63.6（`target_fps=240`）。改为 `CreateWaitableTimerEx(HIGH_RESOLUTION)` 睡掉大部分剩余时间（提前约 0.4 ms 唤醒）+ 末段 <1 ms 自旋，并且不修改全局计时器精度；结果 **238.3 FPS**、`wait≈0`、`pace≈1.33 ms`，超预算不追帧。
4. **FP16 转换后 TopK 留在 FP32，DirectML 图融合直接编译失败。** ORT 默认把部分算子保留为 FP32，TopK 未转换会让 DML 图融合在 `CompileGraph` 报 `E_INVALIDARG`。处理：用 `keep_io_types=True` 保持 I/O 为 FP32，同时把 TopK 转为 FP16，模型正常加载，`run` 6.29 → 3.08 ms（2.04×）。消融进一步确认图融合与 DML 内存 arena 必须保持默认开启：关闭后 FP16 `run` 分别退化到 9.87 ms 与 7.27 ms；会话侧再加 CPU-sync spinning 与高优先级队列，空载 3.20 → 3.08 ms，实机 ABBA 3.79 → 3.49 ms。
5. **兼容性兜底，以及「省掉 CPU 预处理」的正确性证明。** staging `Map(DO_NOT_WAIT)` 在部分驱动返回 `E_INVALIDARG` → 轮询 5 ms 后退回阻塞 `Map`；DirectML 不可用 → CPU；零拷贝不可用 → staging/CPU 输入；FP16 缺失或加载失败 → 同目录 FP32。GPU 预处理与 CPU 参考逐元素比对：最大绝对误差 7.8e-5（512×512 区域 5.3e-5）、平均 < 1e-6、无元素超过 1e-4，证明零拷贝路径没有牺牲数值一致性。

## 检测与选靶

- **模型**：YOLO26m-416（26m，4 类：敌人 0 / 队友 1 / 倒地 2 / 装置 3），类别名从 ONNX 元数据解析；端到端输出 `[1, 300, 6]`。仓库自带 FP16 与 FP32 两份 26m-416 权重；`model_path` 可切换同格式模型。
- **输出适配**：端到端输出已由模型完成 TopK（NMS-free），不再叠加完整 NMS，仅做同类重复框清理（IoU ≥ 0.65），避免把贴近的独立目标误抑制；通道优先模型走按类别 NMS（IoU > 0.45）。
- **选靶**：先按类别优先级过滤（敌人优先，其次倒地；队友/装置只统计显示、不参与瞄准），再在 FOV 内选离准星最近的框；若上一帧目标仍存在（同类、IoU ≥ 0.2、FOV 内）则保持，减少候选跳变。
- **置信度**：代码默认 0.50，随包调校 0.35（FP16 一致性验证即在 0.35 下完成）；范围 0.01–0.99。
- **触发**：瞄准仅在按住触发键时输出，松开立即复位平滑状态与目标跟踪；代码默认 Mouse5，随包配置为鼠标左键。

## 比例控制的视觉辅助瞄准

只有 4 个行为参数；触发键按住才输出，松开即复位。

| # | 参数 | 配置键 | 范围 | 代码默认 | 随包配置 | 行为 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 检测区域边长（吸附半径由其派生） | `roi_side_px` | 100–1152 px | 608 | 416 | ROI 为居中正方形，边长 = 参数值（100 就是 100×100；客户区短边更小则收缩）；吸附半径 = `clamp(ROI/2 − min(96, ROI/6), 40, ROI/2)`，目标框中心到准星距离 ≤ 该半径才入选 |
| 2 | 控制强度 | `aim_strength` | 5–100% | 35% | 57% | 核心区单帧消除剩余误差的比例；核心区为 25% FOV，外圈按 `((1-x)/(1-core))^1.5` 衰减 |
| 3 | 平滑 | `smoothing` | 5–95% | 35% | 54% | 步长 EMA 的 α；越小越稳，越大越跟手 |
| 4 | 瞄准位置 | `bone_preference` | `head` / `chest` | `head` | `chest` | 无关键点模型下的骨骼估算：框顶向下 15% / 38% |

内部固定量：0.75 px 收敛死区、单标准帧限速 40 px、步长夹到不超过剩余距离；方向每帧取当前「准星 → 瞄点」方向，平滑只作用于标量步长、不保留历史方向。因此步长随剩余误差单调收敛，接近目标时进入死区并停住，不会越过目标或产生往复振荡。时间按 60 Hz 标准帧缩放（`dt` 最多等效 4 帧），瞄准部位单帧内不切换。

**手感建议**：从保守值起步——ROI 300–600 px（对应吸附半径约 100–200 px）、强度 30–50%、平滑 30–50%、先 `head`；抖动或过冲时先降强度、降平滑（更稳）或缩小 ROI，跟手不足时再提高平滑与强度。ROI 越大，候选越多、检测区越大、GPU 负载越高。随包配置（ROI 416 / 强度 57% / 平滑 54% / 胸部 / conf 0.35）是一套实机调校值，不是通用最优值。

> 旧键 `fov_radius_px` 仅兼容保留：加载时若没有 `roi_side_px`，按 `align32(2×ceil(clamp(fov,40,480))+192)` 迁移到 `roi_side_px`（旧 40/100/170/200/480 → 288/416/544/608/1152）；保存时同时写出 `roi_side_px` 与兼容镜像 `fov_radius_px = clamp((roi_side−192)/2, 40, 480)`。**100×100 的已知代价**：320 模型需 3.2× 上采样（416 模型 4.16×），远离训练尺度，检测分数可能下降，且边缘目标框更易被裁切。

## 输入时序编排

物理键由 `WH_KEYBOARD_LL` 只观察、不拦截；游戏侧 `autoexec.cfg` 把输出键绑定到动作，物理 W/A/S/D/Space 在 cfg 中 `unbind`，由控制器按方向映射经 kmBoxNet 硬件注入（UDP → USB HID），无设备时可用 SendInput 备用。

- **方向过渡**：移动方向集合变化时，先输出「旧方向 ∪ 新方向」`transition_ms`（0–200 ms；代码默认 50，随包 13），再稳定到新方向。W→A 先发 WA（cfg 的 Y），再稳定为 A（K）；只影响移动键，不参与跳跃状态机。
- **Lurch（移动脉冲）**：按住 Space 期间，当前移动键按 `lurch_down_ms` / `lurch_up_ms` 脉冲（5–100 ms；代码默认 30 / 20，随包 13 / 12）；无移动方向时不产生位移脉冲。
- **Turbo Jump（高频跳跃节拍）**：按住 Space 先保持跳跃键 `turbo_jump_start_delay_ms`（50–500 ms；默认 150，随包 135），随后按 `turbo_jump_down_ms` / `turbo_jump_up_ms` 循环（5–100 ms；默认 13 / 11，随包 12 / 13）。
- **差分输出**：每 tick 只对「期望键集合」与「已注入集合」做差；先抬后按、按 VK 升序；物理键已按住的输出键不重复注入；后端失败不记账，下一 tick 重试。kmBox 断线后由后台线程节流自动重连。
- **回显抑制**：见「技术挑战」第 1 条；SendInput 注入事件带 `LLKHF_INJECTED`，直接过滤。

## 安装与运行

**使用分发包**：`scripts/make_dist.ps1` 生成自包含的 `dist/`（本地构建产物，不入库），包含 Release `apex_helper.exe`、默认 FP16 与 FP32 回退模型、ONNX Runtime / DirectML / DXC、app-local VC++ 运行库、`autoexec.cfg`、调校 `config.json` 与安装文档。把整个文件夹拷到目标机，双击 `apex_helper.exe` 并在 UAC 允许；`INSERT` 显隐叠加层。默认输出后端为 kmBoxNet（UDP，需要设备及 IP / 端口 / 连接码），无设备时在「输出」页切到 SendInput；输入时序编排需要游戏加载 `autoexec.cfg`，只用瞄准可跳过。完整步骤、常见问题与文件清单见 **[docs/安装教学.md](docs/安装教学.md)**。

**从源码构建**（Windows 10/11 x64；Visual Studio 2022 C++ 桌面工作负载；CMake ≥ 3.24）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1   # ONNX Runtime 1.24.4 + DirectML 1.15.4
cmake --preset x64-release
cmake --build --preset x64-release
powershell -ExecutionPolicy Bypass -File scripts\make_dist.ps1    # 生成 dist/ 并用 dumpbin 自检依赖
```

## 配置要点

`config.json` 与 exe 同目录，UTF-8（容忍 BOM）、snake_case；缺字段用默认值、未知字段忽略、越界值按合法区间夹紧。界面改动即时生效，点「保存配置」才写盘。核心项：

| 键 | 含义 | 代码默认 | 随包配置 |
| --- | --- | --- | --- |
| `model_path` | ONNX 模型路径（相对 exe 或绝对路径） | `apex_v26m_416_fp16.onnx` | 同左 |
| `provider` | `auto` / `directml` / `cpu` | `auto` | `auto` |
| `conf_threshold` | 检测置信度（0.01–0.99） | 0.50 | 0.35 |
| `target_fps` | 推理循环目标帧率（30–500；超预算不追帧） | 240 | 240 |
| `roi_side_px` / `aim_strength` / `smoothing` / `bone_preference` | 瞄准 4 参数（吸附半径由 ROI 派生） | 608 / 0.35 / 0.35 / `head` | 416 / 0.57 / 0.54 / `chest` |
| `trigger_vk` | 触发键（按住才输出） | `0x06`（Mouse5） | `1`（左键） |
| `output_backend` | `kmnet` / `sendinput` | `kmnet` | `kmnet` |
| `strafe_enabled` 及节奏项 | 输入时序编排开关；过渡 / Lurch / Turbo Jump / 启动延迟（ms） | `true`；50 / 30·20 / 13·11 / 150 | `true`；13 / 13·12 / 12·13 / 135 |
| `overlay_hotkey_vk` / `ui_scale` | 叠加层显隐热键（默认 INSERT）/ 界面缩放 0.5–3.0 | `0x2D` / 1.0 | 45 / 1.0 |

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `src/capture.*`、`src/capture_feed.*` | DXGI Desktop Duplication；D3D11 compute 预处理；3 槽共享缓冲；最新帧邮箱与无新帧复用；staging/GDI 回退 |
| `src/inference.*` | ORT / DirectML 会话；FP16 → FP32 回退；GPU 共享输入绑定；CPU letterbox；双输出布局解码；按类别 NMS |
| `src/aim.*` | 纯逻辑瞄准（无 Win32 依赖）：比例步长、EMA、限速/死区、FOV、类别优先级、目标滞回 |
| `src/engine.*` | 推理/控制循环；`target_fps` 节拍；触发轮询；`ai_timing.log` v4；状态汇总 |
| `src/strafe.*`、`src/hook.*` | `autoexec.cfg` 解析；方向集合与过渡；Lurch / Turbo Jump 状态机；`WH_KEYBOARD_LL` 观察与回显过滤 |
| `src/output*` | 后端接口；kmBoxNet UDP 硬件注入（含 VK → HID usage）与 SendInput 备用 |
| `src/gui.*`、`src/config.*` | 逐像素 Alpha 叠加层（D3D11 离屏 + `UpdateLayeredWindow`，UI 60 FPS 上限）；配置默认值/夹紧/JSON |
| `tests/` | doctest：aim / capture / capture feed reuse / config / inference / output / strafe / window select（窗口选择 + 窗口化坐标链） |
| `scripts/` | `fetch_deps.ps1`、`convert_fp16.py`、`make_dist.ps1`、`config.dist.json` |
| `docs/` | [安装教学.md](docs/安装教学.md) |
| `third_party/` | vendored imgui、doctest、nlohmann/json、kmBox SDK、DXC |

## 版本历史

| Tag | 提交 | 内容 |
| --- | --- | --- |
| V1.0 | `a0dc6c2` | C++20 + ImGui 重写落地：抓屏 → 推理 → 选靶 → 输出闭环、4 参数比例瞄准、Lurch / Turbo Jump、UAC 清单与单元测试 |
| V1.1 | `89eb761` | 方向切换过渡（W→A 先输出 WA）、Lurch / Turbo Jump 节奏可调、过渡时长可调 |
| V1.3 | `02aed07` | 零拷贝 GPU 输入链、`target_fps`（30–500，默认 240）、20 ms 等帧、`Map` 兼容回退、日志 v3 |
| V1.4 | `69ab2ec` | FP16 默认模型 + FP32 自动回退、DML 会话调优（CPU-sync spinning + 高优先级队列）、`convert_fp16.py` |
| V1.5 | `48ec28c` | 无新帧复用旧帧、PaceTimer 高分辨率节拍、日志 v4（复用次数 / 帧龄）、测试 82 / 82 |
| V1.6 | `e07da3d` / `702cfad` | 检测区域单参数语义（边长 = `roi_side_px`）、旧 FOV 自动迁移、派生吸附半径、1080p/DPI 适配、测试 87 / 87 |
| V1.6.1 | 本提交 | 游戏窗口按进程名匹配 + 排除自身/工具/owner/最小化窗口 + 周期重扫 + `window_probe.log` 探针、窗口模式判定修正、窗口化非零原点坐标链回归；测试 98 / 98 |

> 未发布 V1.2 tag；版本线以仓库实际 tag 为准。

## 技术栈

- **语言 / 构建**：C++20（MSVC x64，`/W4`、`/utf-8`）；CMake ≥ 3.24（VS 2022 preset）；PowerShell 打包。
- **图形**：DXGI Desktop Duplication、D3D11（compute 与离屏 UI）、D3D12 / DirectML、DXC。
- **推理**：ONNX Runtime 1.24.4（DirectML EP）、DirectML 1.15.4；YOLO26m-416 FP16 / FP32。
- **界面 / 系统**：vendored Dear ImGui；D3D11 离屏渲染 + `UpdateLayeredWindow` 逐像素 Alpha；高分辨率可等待定时器；`WH_KEYBOARD_LL`；UAC 清单。
- **输入**：kmBoxNet UDP SDK（vendored）、SendInput 备用、VK → HID usage 映射。
- **数据 / 测试**：vendored nlohmann/json、doctest；`ai_timing.log` v4 分段计时；`scripts/convert_fp16.py`（保持 I/O 为 FP32 的 ONNX FP16 转换）。

## 测试

Release x64：**98 / 98** 用例、**29,613** 断言全部通过（doctest 2.4.11；含真实 26m-416 模型的推理契约用例）。覆盖瞄准比例控制 / 滞回 / 有效吸附半径 / 类别优先级、抓屏 ROI 单参数语义与预处理、派生半径公式与旧 FOV 迁移、工作区窗口 clamp、无新帧复用（槽位不被覆盖、路径切换清理）、配置默认值 / 夹紧 / JSON 往返、推理输出布局与 NMS、VK → HID 映射与后端映射、方向过渡 / Lurch / Turbo Jump 时序，以及游戏窗口选择（进程名优先、全屏 r5apex 压过顶层 981×641 同名干扰窗口、排除自身/工具/owner/最小化/子窗口、回退分级）与窗口化非零原点 `981×641@(667,248) / ROI=443 / model=416` 的模型坐标 → 客户区坐标 → 选靶 → 输出位移全链路。

```powershell
build-release\bin\apex_tests.exe
```

## 许可与使用说明

本仓库未附带 `LICENSE` 文件，当前为私有项目，默认保留所有权利。代码与文档仅用于计算机视觉、实时推理与低延迟输入管线等技术研究与学习；使用者需自行确保遵守游戏服务条款与当地法律法规，作者不对使用后果承担责任。
