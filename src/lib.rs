//! thread_aim_rs 库：CLI（src/main.rs）与图形控制台（src/gui_main.rs）共用的模块。
//!
//! 管线：capture（DXGI 抓屏）→ frame_pipeline（最新帧）→ engine
//! （门控/触发/后座/横移/FOV/瞄准）→ movement（2ms tick 平滑）→ output
//! （SendInput / kmNet）。设计说明见 README.md。

pub mod aim;
pub mod capture;
pub mod config;
pub mod engine;
pub mod frame_pipeline;
pub mod inference;
pub mod keys;
pub mod movement;
pub mod output;
pub mod timing;
pub mod window;