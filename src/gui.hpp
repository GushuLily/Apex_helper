#pragma once
// 叠加层界面（t7）：Win32 逐像素 Alpha 置顶无边框窗口 + D3D11 离屏渲染 + ImGui compact 四分页。
//
// 页面：瞄准（模型/推理参数 + 自瞄参数 + 触发键/骨骼）、身法（启用/cfg 路径/重新解析/键位表）、
//       输出（backend 单选 + kmnet ip/port/连接码 + 实时连接状态）、状态（FPS/推理耗时/provider/目标/
//       身法方向/后端状态/界面缩放/热键）。
// 所有控件改动即时写入配置快照（Engine::set_config）并标记未保存；「保存配置」写入 exe 旁 config.json。
// 透明方案：WS_EX_LAYERED 窗口 + D3D11 离屏渲染（BGRA8，预乘 Alpha）+ UpdateLayeredWindow(ULW_ALPHA)。
#include "config.hpp"
#include "engine.hpp"

#include <windows.h>

namespace gui {

// 运行叠加层消息循环与渲染，直到用户关闭窗口。返回进程退出码（0 = 正常退出）。
// initial_config 作为界面工作副本的初值（一般来自 config::load_app_config）。
int run(HINSTANCE instance, engine::Engine& engine, const config::AppConfig& initial_config);

}  // namespace gui
