//! 命令行入口。
//!
//! 用法：
//!   thread_aim_rs [CONFIG] [--run-for SECONDS] [--init-config PATH]
//!
//! - CONFIG：配置文件路径；默认为可执行文件同目录的 `_config.json`（旧版惯例）。
//!   文件缺失时使用内建默认值并提示。
//! - `--run-for SECONDS`：运行指定秒数后退出（调试/验证用）。
//! - `--init-config PATH`：把默认配置写到 PATH 后退出（首次使用生成配置）。
//! - `--help`：显示用法。
//!
//! 相对 MODEL_PATH 按配置文件所在目录解析（旧版按可执行文件目录解析；
//! 配置放在可执行文件目录时两者等价——见 README“与旧版的差异”）。
//!
//! 启动顺序：配置 → Ctrl+C 处理 → ORT 环境（进程内仅一个 Environment）→
//! 模型 → 输出后端 → 引擎。任何一步失败都给出中文错误并以退出码 1 结束。

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

mod aim;
mod capture;
mod config;
mod engine;
mod frame_pipeline;
mod inference;
mod keys;
mod movement;
mod output;
mod timing;
mod window;

use config::Config;

fn main() {
    // 全局计时器分辨率 1ms（旧版 TimerResolution RAII 一致）。
    let _timer = timing::TimerResolution::new();
    if let Err(error) = run() {
        eprintln!("error: {error}");
        // 双击启动时窗口随退出立即关闭，报错来不及看：交互终端（控制台）
        // 下等待回车再退出；脚本/管道（非终端）下保持立即退出，不阻塞自动化。
        if std::io::stdin().is_terminal() {
            eprintln!("（按回车键退出）");
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
        }
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    // ---- 解析命令行 ----
    let mut args = std::env::args().skip(1);
    let mut config_path: Option<PathBuf> = None;
    let mut run_for: Option<Duration> = None;
    let mut init_config: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--run-for" => {
                let value = args
                    .next()
                    .ok_or("--run-for 需要数字参数（秒）".to_string())?;
                let seconds: f64 = value
                    .parse()
                    .map_err(|_| format!("--run-for：无效数字 {value:?}"))?;
                run_for = Some(Duration::from_secs_f64(seconds.max(0.0)));
            }
            "--init-config" => {
                let value = args.next().ok_or("--init-config 需要路径参数".to_string())?;
                init_config = Some(PathBuf::from(value));
            }
            "--help" | "-h" => {
                println!("用法: thread_aim_rs [CONFIG] [--run-for SECONDS] [--init-config PATH]");
                return Ok(());
            }
            other => {
                if other.starts_with('-') {
                    return Err(format!("未知参数: {other}"));
                }
                config_path = Some(PathBuf::from(other));
            }
        }
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|parent| parent.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let config_path =
        config_path.unwrap_or_else(|| exe_dir.join("_config.json"));
    let config_dir = config_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| exe_dir.clone());

    // ---- --init-config：写默认配置后退出 ----
    if let Some(path) = init_config {
        Config::default()
            .save(&path)
            .map_err(|e| format!("写配置失败 {}: {e}", path.display()))?;
        println!("已写出默认配置: {}", path.display());
        return Ok(());
    }

    // ---- 配置 ----
    let cfg = Config::load(&config_path)?;

    // ---- Ctrl+C → 优雅停止 ----
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = Arc::clone(&stop);
        if let Err(error) = ctrlc::set_handler(move || {
            stop.store(true, Ordering::Relaxed);
        }) {
            eprintln!("warning: 注册 Ctrl+C 处理失败：{error}");
        }
    }

    // ---- 模型路径（相对路径按配置目录解析，须存在）----
    let model_path = resolve_model_path(&cfg.model_path, &config_dir)?;
    eprintln!("model: {}", model_path.display());

    // ---- ORT 环境（一个进程只允许一个 Environment）----
    let env = ort::init()
        .build()
        .map_err(|e| format!("ORT 环境初始化失败：{e}"))?;

    let model = inference::Model::load(&env, &cfg, &model_path)
        .map_err(|e| e.to_string())?;
    eprintln!(
        "model_size={} EP={}",
        model.model_size, model.provider_name
    );

    // ---- 输出后端 ----
    let backend = output::make_backend(&cfg).map_err(|e| e.to_string())?;
    eprintln!("backend: {}", backend.name());
    eprintln!(
        "grab_size={} fps_limit={} backend={}（Ctrl+C 退出）",
        cfg.grab_size(model.model_size as i32),
        cfg.fps_limit,
        cfg.output_backend,
    );

    // ---- 引擎 ----
    let mut engine =
        engine::Engine::new(&cfg, model, backend).map_err(|e| e.to_string())?;
    engine.run(stop, run_for).map_err(|e| e.to_string())?;
    eprintln!("已退出");
    Ok(())
}

/// 旧版 resolve_model 的语义：绝对路径原样使用；相对路径按基准目录解析；
/// 必须存在，否则报错。
fn resolve_model_path(model_path: &str, config_dir: &Path) -> Result<PathBuf, String> {
    let path = Path::new(model_path);
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        config_dir.join(path)
    };
    if !resolved.is_file() {
        return Err(format!("模型文件不存在: {}", resolved.display()));
    }
    Ok(resolved)
}