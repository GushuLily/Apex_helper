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
    /// 吸附强度：误差为 0 时每帧每轴移动量上限（屏幕像素）。
    /// 吸附曲线 move = range/(dist+range)·max —— 离目标越近吸附越强，越远越弱。
    pub aim_stick_max: f64,
    /// 吸附范围（px）：误差达到该值时吸附量减半；越大远距保留越多吸附。
    pub aim_stick_range: f64,
    /// 移动线程每 tick 的最小步长（px），避免“一顿一动”。
    pub min_move_px: f64,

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

    // ---- 身法辅助（旧版 strafe_helper 移植）----
    /// 身法辅助总开关（仍需前台窗口匹配才生效）。
    pub strafe_helper_enabled: bool,
    /// 身法启动热键 / 停止热键（按键名；"0" = 不绑定）。
    pub strafe_start_hotkey: String,
    pub strafe_stop_hotkey: String,
    /// 方向防抖（ms）：物理方向键状态稳定该时长后才应用到合成状态（0 = 关）。
    pub strafe_direction_debounce_ms: i32,
    /// "cfg" = 物理 WASD/Space 映射到 Apex cfg 绑定键（O/P/K/L/U/Y/I/H/J）；
    /// "wasd" = 直接脉冲 WASD 与跳跃键。
    pub strafe_key_mode: String,
    // ---- lurch（帮蹲连发）----
    pub strafe_lurch_enabled: bool,
    /// lurch 触发键（按住该键才进入 lurch）。
    pub strafe_lurch_trigger: String,
    /// 按住触发键后延迟多少 ms 才启动 lurch。
    pub strafe_lurch_start_delay_ms: i32,
    /// lurch 脉冲周期：松开相位时长（ms）。
    pub strafe_lurch_delay_ms: i32,
    /// lurch 脉冲周期：按下相位时长（ms）。
    pub strafe_lurch_down_ms: i32,
    /// 方向键松开后的余韵（ms）：余韵内该方向仍参与 lurch 对角组合。
    pub strafe_lurch_trail_ms: i32,
    // ---- turbo jump（连跳）----
    pub strafe_turbo_jump_enabled: bool,
    /// turbo 触发键（与 lurch 共用启动延迟参考）。
    pub strafe_turbo_jump_key: String,
    pub strafe_turbo_jump_start_delay_ms: i32,
    pub strafe_turbo_jump_delay_ms: i32,
    pub strafe_turbo_jump_down_ms: i32,
    /// 连跳期间自动按住蹲（Ctrl）；玩家自己按蹲时让位。
    pub strafe_turbo_jump_crouch_enabled: bool,
    /// 连跳帮近战：turbo 激活后延迟按一下 V。
    pub strafe_turbo_melee_enabled: bool,
    pub strafe_turbo_melee_start_delay_ms: i32,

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
            aim_stick_max: 24.0,
            aim_stick_range: 96.0,
            min_move_px: 1.0,
            key_strafe_mouse_enabled: true,
            key_strafe_mouse_move_px: 5.0,
            trigger_button: "left".to_string(),
            trigger_button1: "side2".to_string(),
            center_click_hold_ms: 0,
            center_click_width_percent: 80,
            center_click_aim_enabled: true,
            foreground_window_keyword: "Apex".to_string(),
            y_movement_scale: 1.0,
            strafe_helper_enabled: true,
            strafe_start_hotkey: "0".to_string(),
            strafe_stop_hotkey: "0".to_string(),
            strafe_direction_debounce_ms: 0,
            strafe_key_mode: "cfg".to_string(),
            strafe_lurch_enabled: true,
            strafe_lurch_trigger: "Space".to_string(),
            strafe_lurch_start_delay_ms: 150,
            strafe_lurch_delay_ms: 13,
            strafe_lurch_down_ms: 11,
            strafe_lurch_trail_ms: 0,
            strafe_turbo_jump_enabled: true,
            strafe_turbo_jump_key: "Space".to_string(),
            strafe_turbo_jump_start_delay_ms: 150,
            strafe_turbo_jump_delay_ms: 10,
            strafe_turbo_jump_down_ms: 5,
            strafe_turbo_jump_crouch_enabled: true,
            strafe_turbo_melee_enabled: false,
            strafe_turbo_melee_start_delay_ms: 0,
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
        self.aim_stick_max = self.aim_stick_max.max(0.0);
        self.aim_stick_range = self.aim_stick_range.max(0.0);
        self.min_move_px = clamp(self.min_move_px, 0.0, 20.0);
        self.key_strafe_mouse_move_px = clamp(self.key_strafe_mouse_move_px, 0.0, 200.0);
        self.center_click_hold_ms = self.center_click_hold_ms.clamp(0, 500);
        self.center_click_width_percent = self.center_click_width_percent.clamp(1, 100);
        self.y_movement_scale = clamp(self.y_movement_scale, 0.0, 1.0);
        if !matches!(self.strafe_key_mode.as_str(), "cfg" | "wasd") {
            warn("STRAFE_KEY_MODE", "必须为 cfg/wasd，回退 cfg");
            self.strafe_key_mode = "cfg".into();
        }
        self.strafe_direction_debounce_ms = self.strafe_direction_debounce_ms.clamp(0, 500);
        self.strafe_lurch_start_delay_ms = self.strafe_lurch_start_delay_ms.clamp(0, 2000);
        self.strafe_lurch_delay_ms = self.strafe_lurch_delay_ms.clamp(1, 1000);
        self.strafe_lurch_down_ms = self.strafe_lurch_down_ms.clamp(0, 100);
        self.strafe_lurch_trail_ms = self.strafe_lurch_trail_ms.clamp(0, 300);
        self.strafe_turbo_jump_start_delay_ms = self.strafe_turbo_jump_start_delay_ms.clamp(0, 2000);
        self.strafe_turbo_jump_delay_ms = self.strafe_turbo_jump_delay_ms.clamp(1, 1000);
        self.strafe_turbo_jump_down_ms = self.strafe_turbo_jump_down_ms.clamp(0, 100);
        self.strafe_turbo_melee_start_delay_ms = self.strafe_turbo_melee_start_delay_ms.clamp(0, 2000);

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
        assert_eq!(back.aim_stick_max, cfg.aim_stick_max);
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
