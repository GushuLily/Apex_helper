//! thread_aim_rs 库：CLI（src/main.rs）与图形控制台（src/gui_main.rs）共用的模块。
//!
//! 管线：capture（DXGI 抓屏）→ frame_pipeline（最新帧）→ engine
//! （门控/触发/横移/FOV/吸附瞄准）+ strafe（身法辅助）→ movement
//! （2ms tick 平滑）→ output（SendInput / kmNet）。设计说明见 README.md。

pub mod aim;
pub mod capture;
pub mod config;
pub mod engine;
pub mod frame_pipeline;
pub mod inference;
pub mod keys;
pub mod movement;
pub mod output;
pub mod strafe;
pub mod timing;
pub mod window;