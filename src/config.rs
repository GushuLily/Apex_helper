//! 配置加载、校验与派生值计算。
//!
//! 第一性原理设计：
//! - 配置文件是唯一事实来源：所有可调参数都从 JSON 进入，代码里不留散落
//!   的硬编码常量（派生值除外，如 grab_size）。
//! - 文件缺失 → 使用内建默认值，程序照常启动（与旧版行为一致）。
//! - 未知键被忽略（serde 默认行为），因此旧的 `_config.json` 可以直接加载。
//! - 加载后在 `normalize()` 一处完成全部夹紧与枚举校验，下游模块因此
//!   不需要再防御非法值——这是相对旧版（夹紧散落在各使用点）的改进。

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// 全部可调参数。键名与旧版 `_config.json` 一致（SCREAMING_SNAKE_CASE）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "SCREAMING_SNAKE_CASE")]
pub struct Config {
    // ---- 模型与推理 ----
    /// ONNX 模型路径。相对路径相对配置文件所在目录解析（无配置文件时相对 exe 目录）。
    pub model_path: String,
    /// 输出布局说明（v5/v8/v26）。当前管线只消费 [1,5,N]/[1,N,5] 布局，
    /// 此字段保留用于与旧版配置/文档兼容。
    pub model_type: String,
    /// auto / directml / cpu。auto 优先 DirectML，失败回退 CPU。
    pub execution_provider: String,
    /// true = 输入 0-255 原值；false = 归一化到 0-1。
    pub input_255: bool,

    // ---- 屏幕、截图与推理频率 ----
    pub screen_x: i32,
    pub screen_y: i32,
    /// 抓屏区域 = model_size × 归一化倍率（0.75/1/1.5/2）。
    pub grab_size_scale: f64,
    pub output_index: u32,
    pub dml_device_id: u32,
    /// 主循环帧率上限；0 = 不限帧。
    pub fps_limit: f64,

    // ---- 目标选择与检测过滤 ----
    pub target: i32,
    /// 检测框内瞄准点比例（0..1）。
    pub post_x: f64,
    pub post_y: f64,
    pub iou_t: f64,
    pub conf_t: f64,
    /// 目标与准星距离上限（px）；0 = 不限制。
    pub fov_limit: f64,
    /// 按住右键（ADS）时的检测 FOV；0 = 沿用 fov_limit。
    pub fov_limit_ads: f64,
    /// nearest = 框中心离准星最近；largest = 框面积最大。
    pub target_select: String,

    // ---- 瞄准输出 ----
    pub game_sensitivity: f64,
    pub game_fov: f64,
    /// 每帧每轴最大移动量（屏幕像素），曲线渐近值 a。
    pub aim_max_move: f64,
    /// 曲线常数 c：误差达到 c 时移动量为 a 的一半。move = x/(x+c)·a。
    pub aim_curve_c: f64,
    /// 中心左键跟随的独立 a；0 = 沿用 aim_max_move。
    pub center_click_aim_max_move: f64,
    /// 移动线程每 tick 的最小步长（px），避免“一顿一动”。
    pub min_move_px: f64,

    // ---- 后座力 ----
    /// 单下压频率（每秒次数），同时决定旋转压枪的每秒圈数。
    pub recoil_manual_rate: f64,
    /// 单下压幅度基数。
    pub recoil_manual_down: f64,
    pub recoil_spin_enabled: bool,
    pub recoil_spin_radius_px: f64,
    pub recoil_spin_counterclockwise: bool,

    // ---- 触发键横移补偿 ----
    /// 触发键按住时，键盘 A → 鼠标右移、D → 鼠标左移。
    pub key_strafe_mouse_enabled: bool,
    pub key_strafe_mouse_move_px: f64,

    // ---- 触发键与窗口 ----
    /// 主瞄准触发键：left / right / side1 / side2 / none。
    pub trigger_button: String,
    /// 中心左键（跟随瞄准）触发键。
    pub trigger_button1: String,
    pub center_click_hold_ms: i32,
    pub center_click_width_percent: i32,
    pub center_click_aim_enabled: bool,
    /// 前台窗口标题关键字（不区分大小写）；空 = 不限制。
    pub foreground_window_keyword: String,

    // ---- 输出 ----
    pub y_movement_scale: f64,

    // ---- 准星找色 ----
    pub crosshair_color_enabled: bool,
    pub crosshair_color_r: i32,
    pub crosshair_color_g: i32,
    pub crosshair_color_b: i32,
    pub crosshair_color_tolerance: i32,
    pub crosshair_search_radius: i32,

    // ---- 鼠标输出后端 ----
    /// sendinput / kmnet / hybrid。
    pub output_backend: String,
    pub kmnet_ip: String,
    pub kmnet_port: String,
    pub kmnet_mac: String,
    /// 加密包（XXTEA，防抓包特征）。
    pub kmnet_encrypted: bool,
    /// 物理键鼠监控端口；0 = 运行时随机 1000..=3000（避免冲突）。
    pub kmnet_monitor_port: u16,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            model_path: "legacy/lib/Apex.onnx".to_string(),
            model_type: "v8".to_string(),
            execution_provider: "auto".to_string(),
            input_255: false,
            screen_x: 2560,
            screen_y: 1440,
            grab_size_scale: 1.0,
            output_index: 0,
            dml_device_id: 0,
            fps_limit: 80.0,
            target: 0,
            post_x: 0.5,
            post_y: 0.28,
            iou_t: 0.48,
            conf_t: 0.2,
            fov_limit: 160.0,
            fov_limit_ads: 80.0,
            target_select: "nearest".to_string(),
            game_sensitivity: 1.2,
            game_fov: 106.0,
            aim_max_move: 24.0,
            aim_curve_c: 96.0,
            center_click_aim_max_move: 6.0,
            min_move_px: 1.0,
            recoil_manual_rate: 20.0,
            recoil_manual_down: 0.16,
            recoil_spin_enabled: true,
            recoil_spin_radius_px: 1.0,
            recoil_spin_counterclockwise: true,
            key_strafe_mouse_enabled: true,
            key_strafe_mouse_move_px: 5.0,
            trigger_button: "left".to_string(),
            trigger_button1: "side2".to_string(),
            center_click_hold_ms: 0,
            center_click_width_percent: 80,
            center_click_aim_enabled: true,
            foreground_window_keyword: "Apex".to_string(),
            y_movement_scale: 1.0,
            crosshair_color_enabled: false,
            crosshair_color_r: 0,
            crosshair_color_g: 255,
            crosshair_color_b: 0,
            crosshair_color_tolerance: 40,
            crosshair_search_radius: 80,
            output_backend: "kmnet".to_string(),
            kmnet_ip: "192.168.2.188".to_string(),
            kmnet_port: "4240".to_string(),
            kmnet_mac: "B1D97019".to_string(),
            kmnet_encrypted: false,
            kmnet_monitor_port: 0,
        }
    }
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.clamp(lo, hi)
}

fn warn(key: &str, message: &str) {
    eprintln!("config: {key}: {message}");
}

impl Config {
    /// 加载配置。文件缺失时使用内建默认值（仍视为成功）；JSON 语法错误视为致命错误。
    pub fn load(path: &Path) -> Result<Config, String> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(_) => {
                eprintln!(
                    "config: 未找到 {}，使用内建默认值\n\
                     config: 提示：运行 \"thread_aim_rs.exe --init-config {}\" 生成配置；\n\
                     config: 相对 MODEL_PATH 按配置文件所在目录解析，请把配置与模型放对位置。",
                    path.display(),
                    path.display()
                );
                let mut cfg = Config::default();
                cfg.normalize();
                return Ok(cfg);
            }
        };
        let mut cfg: Config = serde_json::from_str(&text)
            .map_err(|e| format!("配置解析失败 {}: {e}", path.display()))?;
        cfg.normalize();
        Ok(cfg)
    }

    /// 以 pretty JSON 写出（供 `--init-config` 与未来 GUI 使用）。
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(path, text)
    }

    /// 一处完成全部夹紧与枚举校验。
    pub fn normalize(&mut self) {
        if !matches!(self.execution_provider.as_str(), "auto" | "directml" | "cpu") {
            warn("EXECUTION_PROVIDER", "必须为 auto/directml/cpu，回退 auto");
            self.execution_provider = "auto".into();
        }
        if !matches!(self.output_backend.as_str(), "sendinput" | "kmnet" | "hybrid") {
            warn("OUTPUT_BACKEND", "必须为 sendinput/kmnet/hybrid，回退 sendinput");
            self.output_backend = "sendinput".into();
        }
        if !matches!(self.target_select.as_str(), "nearest" | "largest") {
            warn("TARGET_SELECT", "必须为 nearest/largest，回退 nearest");
            self.target_select = "nearest".into();
        }

        self.screen_x = self.screen_x.max(1);
        self.screen_y = self.screen_y.max(1);
        self.fps_limit = self.fps_limit.max(0.0);
        self.post_x = clamp(self.post_x, 0.0, 1.0);
        self.post_y = clamp(self.post_y, 0.0, 1.0);
        self.iou_t = clamp(self.iou_t, 0.0, 1.0);
        self.conf_t = clamp(self.conf_t, 0.0, 1.0);
        self.fov_limit = self.fov_limit.max(0.0);
        self.fov_limit_ads = self.fov_limit_ads.max(0.0);
        self.game_sensitivity = clamp(self.game_sensitivity, 0.01, 20.0);
        self.game_fov = clamp(self.game_fov, 1.0, 179.0);
        self.aim_max_move = self.aim_max_move.max(0.0);
        self.aim_curve_c = self.aim_curve_c.max(0.0);
        self.center_click_aim_max_move = self.center_click_aim_max_move.max(0.0);
        self.min_move_px = clamp(self.min_move_px, 0.0, 20.0);
        self.recoil_manual_rate = clamp(self.recoil_manual_rate, 1.0, 500.0);
        self.recoil_manual_down = clamp(self.recoil_manual_down, 0.0, 50.0);
        self.recoil_spin_radius_px = self.recoil_spin_radius_px.max(0.0);
        self.key_strafe_mouse_move_px = clamp(self.key_strafe_mouse_move_px, 0.0, 200.0);
        self.center_click_hold_ms = self.center_click_hold_ms.clamp(0, 500);
        self.center_click_width_percent = self.center_click_width_percent.clamp(1, 100);
        self.y_movement_scale = clamp(self.y_movement_scale, 0.0, 1.0);
        self.crosshair_color_r = self.crosshair_color_r.clamp(0, 255);
        self.crosshair_color_g = self.crosshair_color_g.clamp(0, 255);
        self.crosshair_color_b = self.crosshair_color_b.clamp(0, 255);
        self.crosshair_color_tolerance = self.crosshair_color_tolerance.clamp(0, 255);
        self.crosshair_search_radius = self.crosshair_search_radius.clamp(1, 500);

        if self.kmnet_ip.trim().is_empty() {
            self.kmnet_ip = "192.168.2.188".into();
        }
        if self.kmnet_port.trim().is_empty() {
            self.kmnet_port = "4240".into();
        }
        if self.kmnet_mac.trim().is_empty() {
            self.kmnet_mac = "B1D97019".into();
        }
    }

    /// 由模型输入尺寸与倍率派生抓屏区域边长（与旧版 grab_size_from_scale 一致）。
    pub fn grab_size(&self, model_size: i32) -> i32 {
        grab_size_from(model_size, self.grab_size_scale)
    }
}

/// 归一到最近的可用倍率：0.75x / 1x / 1.5x / 2x（与旧版一致）。
pub fn normalized_grab_scale(scale: f64) -> f64 {
    const OPTIONS: [f64; 4] = [0.75, 1.0, 1.5, 2.0];
    let mut best = 1.0;
    let mut best_diff = (scale - 1.0).abs();
    for &option in &OPTIONS {
        let diff = (scale - option).abs();
        if diff < best_diff {
            best_diff = diff;
            best = option;
        }
    }
    best
}

pub fn grab_size_from(model_size: i32, scale: f64) -> i32 {
    ((model_size as f64) * normalized_grab_scale(scale)).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grab_scale_snaps_to_supported_options() {
        assert_eq!(normalized_grab_scale(0.75), 0.75);
        assert_eq!(normalized_grab_scale(0.9), 1.0);
        assert_eq!(normalized_grab_scale(1.4), 1.5);
        assert_eq!(normalized_grab_scale(1.8), 2.0);
        assert_eq!(normalized_grab_scale(100.0), 2.0);
        // legacy 是纯最近邻语义：0 距 0.75（0.75）比距 1.0（1.0）近 → 0.75。
        // （legacy 在配置加载时对 scale ≤ 0 抛错，此分支仅直接调用可达。）
        assert_eq!(normalized_grab_scale(0.0), 0.75);
    }

    #[test]
    fn grab_size_derives_from_model_size() {
        assert_eq!(grab_size_from(640, 1.0), 640);
        assert_eq!(grab_size_from(640, 0.75), 480);
        assert_eq!(grab_size_from(640, 1.5), 960);
    }

    #[test]
    fn defaults_roundtrip_through_json() {
        let cfg = Config::default();
        let text = serde_json::to_string(&cfg).unwrap();
        let back: Config = serde_json::from_str(&text).unwrap();
        assert_eq!(back.kmnet_port, cfg.kmnet_port);
        assert_eq!(back.aim_max_move, cfg.aim_max_move);
        assert!(text.contains("\"OUTPUT_BACKEND\""));
        assert!(text.contains("\"KMNET_IP\""));
    }

    #[test]
    fn legacy_keys_are_accepted_and_normalized() {
        // 旧版 _config.json 的键名必须能直接加载（含已被本版移除的键）。
        let legacy = r#"{
            "MODEL_PATH": "lib/Apex.onnx",
            "MODEL_SIZE": 640,
            "OUTPUT_BACKEND": "bogus",
            "FOV_LIMIT_ADS": 0,
            "CENTER_CLICK_HOLD_MS": 9999,
            "Y_MOVEMENT_SCALE": 5,
            "LANGUAGE": "zh-CN",
            "NETWORK_MODE": "single",
            "CARD_KEY": "26U6Q7AYB5"
        }"#;
        let mut cfg: Config = serde_json::from_str(legacy).unwrap();
        cfg.normalize();
        assert_eq!(cfg.output_backend, "sendinput");
        assert_eq!(cfg.center_click_hold_ms, 500);
        assert_eq!(cfg.y_movement_scale, 1.0);
    }
}