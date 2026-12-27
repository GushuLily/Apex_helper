//! thread_aim_rs 库：单程序（src/main.rs）的引擎模块。
//!
//! 管线：capture（DXGI 抓屏）→ inference（ONNX）→ aim（选靶/吸附）→
//! output（SendInput / kmNet 鼠标位移）；hook（WH_KEYBOARD_LL 物理按键）→
//! strafe（SOCD / Lurch / 连跳）→ output 键盘按键。

pub mod aim;
pub mod capture;
pub mod config;
pub mod engine;
pub mod hook;
pub mod inference;
pub mod keys;
pub mod output;
pub mod strafe;