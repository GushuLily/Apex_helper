//! 配置：exe 同目录 `_config.json` 是唯一事实来源；文件缺失时用内建默认值。
//!
//! 设计约定：所有夹紧与枚举校验集中在 `normalize()` 一处，下游模块不再防御
//! 非法值；未知 JSON 键被忽略（serde 默认），旧配置文件可直接加载。

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// 全部可调参数。键名沿用 SCREAMING_SNAKE_CASE。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "SCREAMING_SNAKE_CASE")]
pub struct Config {
    // ---- 模型与推理 ----
    /// ONNX 模型路径；相对路径按配置文件所在目录解析。
    pub model_path: String,
    /// auto / directml / cpu。
    pub execution_provider: String,
    /// true = 输入 0-255 原值；false = 归一化 0-1。
    pub input_255: bool,
    pub dml_device_id: u32,
    /// DXGI 复制输出索引（多显示器时选游戏所在适配器输出）。
    pub output_index: u32,
    /// 主循环帧率上限；0 = 不限帧。
    pub fps_limit: f64,

    // ---- 抓屏 ----
    pub screen_x: i32,
    pub screen_y: i32,
    /// 抓屏区域 = model_size × 归一化倍率（0.75/1/1.5/2）。
    pub grab_size_scale: f64,

    // ---- 检测与选靶 ----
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
    /// 吸附强度：误差为 0 时每帧每轴移动上限（屏幕像素）。
    pub aim_stick_max: f64,
    /// 吸附范围（px）：误差达该值时吸附量减半。
    pub aim_stick_range: f64,
    pub y_movement_scale: f64,

    // ---- 触发与门控 ----
    /// 主瞄准触发键：left / right / side1 / side2 / none。
    pub trigger_button: String,
    /// 中心跟随触发键：按住且目标位于屏幕中心带内才瞄。
    pub trigger_button1: String,
    /// 中心带宽度（占屏宽百分比）。
    pub center_follow_width_percent: i32,
    /// 前台窗口标题关键字（不区分大小写）；空 = 不限制。
    pub foreground_window_keyword: String,

    // ---- 输出后端（鼠标与身法按键共用）----
    /// sendinput / kmnet。
    pub output_backend: String,
    pub kmnet_ip: String,
    pub kmnet_port: String,
    pub kmnet_mac: String,
    /// 加密包（XXTEA）。
    pub kmnet_encrypted: bool,

    // ---- 身法辅助 ----
    pub strafe_enabled: bool,
    /// 游戏侧按键绑定文件（autoexec.cfg 风格）；解析失败回退内建默认映射。
    pub strafe_cfg_path: String,
    /// SOCD 后输入优先（Snap Tap）。
    pub strafe_snaptap: bool,
    /// Lurch：按住触发键期间按周期松开/按下当前方向键。
    pub strafe_lurch_enabled: bool,
    pub strafe_lurch_trigger: String,
    /// Lurch 按下相位时长（ms）。
    pub strafe_lurch_down_ms: i32,
    /// Lurch 松开相位时长（ms）。
    pub strafe_lurch_gap_ms: i32,
    /// 连跳：按住跳跃键期间按周期脉冲 cfg 绑定的跳跃键。
    pub strafe_turbo_jump_enabled: bool,
    pub strafe_turbo_jump_key: String,
    pub strafe_turbo_jump_down_ms: i32,
    pub strafe_turbo_jump_gap_ms: i32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            model_path: "legacy/lib/Apex.onnx".to_string(),
            execution_provider: "auto".to_string(),
            input_255: false,
            dml_device_id: 0,
            output_index: 0,
            fps_limit: 80.0,
            screen_x: 2560,
            screen_y: 1440,
            grab_size_scale: 1.0,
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
            y_movement_scale: 1.0,
            trigger_button: "left".to_string(),
            trigger_button1: "side2".to_string(),
            center_follow_width_percent: 80,
            foreground_window_keyword: "Apex".to_string(),
            output_backend: "kmnet".to_string(),
            kmnet_ip: "192.168.2.188".to_string(),
            kmnet_port: "4240".to_string(),
            kmnet_mac: "B1D97019".to_string(),
            kmnet_encrypted: false,
            strafe_enabled: true,
            strafe_cfg_path: "autoexec.cfg".to_string(),
            strafe_snaptap: true,
            strafe_lurch_enabled: true,
            strafe_lurch_trigger: "Space".to_string(),
            strafe_lurch_down_ms: 10,
            strafe_lurch_gap_ms: 5,
            strafe_turbo_jump_enabled: true,
            strafe_turbo_jump_key: "Space".to_string(),
            strafe_turbo_jump_down_ms: 5,
            strafe_turbo_jump_gap_ms: 10,
        }
    }
}

impl Config {
    /// 抓屏边长 = model_size × grab_size_scale（16 对齐）。
    pub fn grab_size(&self, model_size: i32) -> i32 {
        (((model_size as f64) * self.grab_size_scale) as i32) & !15
    }

    /// 加载配置。文件缺失时使用内建默认值（仍视为成功）；JSON 语法错误为致命错误。
    pub fn load(path: &Path) -> Result<Config, String> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text.trim_start_matches('\u{feff}').to_string(),
            Err(_) => {
                eprintln!("config: 未找到 {}，使用内建默认值", path.display());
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

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(path, text)
    }

    /// 一处完成全部夹紧与枚举校验。
    pub fn normalize(&mut self) {
        if !matches!(self.execution_provider.as_str(), "auto" | "directml" | "cpu") {
            eprintln!("config: EXECUTION_PROVIDER 回退 auto");
            self.execution_provider = "auto".into();
        }
        if !matches!(self.output_backend.as_str(), "sendinput" | "kmnet") {
            eprintln!("config: OUTPUT_BACKEND 回退 sendinput");
            self.output_backend = "sendinput".into();
        }
        if !matches!(self.target_select.as_str(), "nearest" | "largest") {
            self.target_select = "nearest".into();
        }
        self.screen_x = self.screen_x.max(1);
        self.screen_y = self.screen_y.max(1);
        self.fps_limit = self.fps_limit.max(0.0);
        self.grab_size_scale = [0.75, 1.0, 1.5, 2.0]
            .iter()
            .fold(f64::MAX, |best, &option| {
                if (option - self.grab_size_scale).abs() < (best - self.grab_size_scale).abs() {
                    option
                } else {
                    best
                }
            });
        self.post_x = self.post_x.clamp(0.0, 1.0);
        self.post_y = self.post_y.clamp(0.0, 1.0);
        self.iou_t = self.iou_t.clamp(0.0, 1.0);
        self.conf_t = self.conf_t.clamp(0.0, 1.0);
        self.fov_limit = self.fov_limit.max(0.0);
        self.fov_limit_ads = self.fov_limit_ads.max(0.0);
        self.game_sensitivity = self.game_sensitivity.clamp(0.01, 20.0);
        self.game_fov = self.game_fov.clamp(1.0, 179.0);
        self.aim_stick_max = self.aim_stick_max.max(0.0);
        self.aim_stick_range = self.aim_stick_range.max(0.0);
        self.y_movement_scale = self.y_movement_scale.clamp(0.0, 1.0);
        self.center_follow_width_percent = self.center_follow_width_percent.clamp(1, 100);
        self.strafe_lurch_down_ms = self.strafe_lurch_down_ms.clamp(1, 500);
        self.strafe_lurch_gap_ms = self.strafe_lurch_gap_ms.clamp(1, 500);
        self.strafe_turbo_jump_down_ms = self.strafe_turbo_jump_down_ms.clamp(1, 500);
        self.strafe_turbo_jump_gap_ms = self.strafe_turbo_jump_gap_ms.clamp(1, 500);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_roundtrip_through_json() {
        let cfg = Config::default();
        let text = serde_json::to_string(&cfg).unwrap();
        let back: Config = serde_json::from_str(&text).unwrap();
        assert_eq!(back.output_backend, cfg.output_backend);
        assert_eq!(back.strafe_cfg_path, "autoexec.cfg");
    }

    #[test]
    fn grab_size_derives_from_model_size() {
        let mut cfg = Config::default();
        assert_eq!(cfg.grab_size(640), 640);
        cfg.grab_size_scale = 0.75;
        assert_eq!(cfg.grab_size(640), 480);
        cfg.grab_size_scale = 1.5;
        assert_eq!(cfg.grab_size(640), 960);
    }

    #[test]
    fn normalize_clamps_and_snaps() {
        let mut cfg = Config::default();
        cfg.grab_size_scale = 1.3;
        cfg.fov_limit = -5.0;
        cfg.strafe_lurch_gap_ms = 0;
        cfg.output_backend = "nope".into();
        cfg.normalize();
        assert_eq!(cfg.grab_size_scale, 1.5);
        assert_eq!(cfg.fov_limit, 0.0);
        assert_eq!(cfg.strafe_lurch_gap_ms, 1);
        assert_eq!(cfg.output_backend, "sendinput");
    }
}
