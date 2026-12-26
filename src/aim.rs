//! 瞄准决策核心。
//!
//! 第一性原理分工：本模块只含“纯决策”——坐标换算、选靶、移动曲线、
//! 后座/旋转状态、准星找色。所有 I/O（抓屏、推理、鼠标输出）都在别的
//! 模块，因此这里的每个公式都可以直接单元测试。
//!
//! 坐标系约定（与旧版的差异，见 README）：
//! - 帧 = 抓屏区域（grab_size × grab_size BGRA），1 帧像素 = 1 屏幕像素；
//! - 检测框是模型坐标（model_size × model_size）；
//! - coordinate_scale = grab/model 把检测框映射到帧坐标；
//! - 准星在帧中心（或找色结果），同为帧坐标；
//! - 误差是屏幕像素，mupp（mouse units per pixel）把它换算成鼠标计数。
//! 旧版帧是模型尺寸（GPU 把 grab 放大到 model），GRAB_SIZE_SCALE ≠ 1 时
//! 帧像素 ≠ 屏幕像素，mupp 会过冲 1/scale 倍；本版帧直接就是 grab 尺寸，
//! 从结构上消除这类错误。

use std::time::Instant;

use crate::config::Config;

/// 一个 NMS 后的检测框（模型坐标）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub score: f32,
    pub class_id: i32,
}

/// 坐标映射后的候选目标（帧坐标）。
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub center_x: f64,
    pub center_y: f64,
    pub width: f64,
    pub height: f64,
    /// 框内实际瞄准点：中心 + (POST_X/Y − 0.5) × 尺寸。
    pub aim_x: f64,
    pub aim_y: f64,
}

/// 按目标类别过滤检测框并映射到帧坐标，生成候选。
pub fn build_candidates(
    detections: &[Detection],
    target: i32,
    coordinate_scale: f64,
    post_x: f64,
    post_y: f64,
) -> Vec<Candidate> {
    detections
        .iter()
        .filter(|d| d.class_id == target)
        .map(|d| {
            let width = (d.x2 - d.x1) * coordinate_scale;
            let height = (d.y2 - d.y1) * coordinate_scale;
            let center_x = (d.x1 + d.x2) * 0.5 * coordinate_scale;
            let center_y = (d.y1 + d.y2) * 0.5 * coordinate_scale;
            Candidate {
                center_x,
                center_y,
                width,
                height,
                aim_x: center_x + (post_x - 0.5) * width,
                aim_y: center_y + (post_y - 0.5) * height,
            }
        })
        .collect()
}

/// 选靶：largest = 框面积最大；nearest = 框中心离准星最近。
/// 返回候选下标；候选为空时返回 None。平局取先发布者（与旧版一致）。
pub fn select_target(
    candidates: &[Candidate],
    crosshair_x: f64,
    crosshair_y: f64,
    largest: bool,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    if largest {
        let mut best_area = -1.0f64;
        for (index, candidate) in candidates.iter().enumerate() {
            let area = candidate.width * candidate.height;
            if area > best_area {
                best_area = area;
                best = Some(index);
            }
        }
    } else {
        let mut best_distance = f64::MAX;
        for (index, candidate) in candidates.iter().enumerate() {
            let distance =
                (candidate.center_x - crosshair_x).hypot(candidate.center_y - crosshair_y);
            if distance < best_distance {
                best_distance = distance;
                best = Some(index);
            }
        }
    }
    best
}

/// Apex（Source 引擎）鼠标校正：修正 1 屏幕像素误差需要多少鼠标计数。
///
/// - DegreePerMouseCount = sens × m_yaw（m_yaw = 0.022，Source 固定）；
/// - 游戏内 FOV 以 4:3 为基准，按屏幕宽高比展开真实水平视场：
///   theta_real = 2·atan(tan(fov/2) × aspect/(4/3))；
/// - 屏幕中心每度像素 = tan(theta_real/2) × 180/π / (screenW/2)；
/// - 返回 max(1e-4, degrees_per_pixel / degrees_per_count)。
pub fn apex_mouse_units_per_screen_pixel(
    sensitivity: f64,
    fov: f64,
    screen_x: i32,
    screen_y: i32,
) -> f64 {
    const K_M_YAW: f64 = 0.022;
    let sens = sensitivity.clamp(0.01, 20.0);
    let aspect = screen_x as f64 / (screen_y.max(1)) as f64;
    let fov_rad = fov.clamp(1.0, 179.0).to_radians();
    let theta_real = 2.0 * ((fov_rad / 2.0).tan() * (aspect / (4.0 / 3.0))).atan();
    let degrees_per_pixel = (theta_real / 2.0).tan() * 180.0 / std::f64::consts::PI
        / (screen_x as f64 / 2.0);
    let degrees_per_count = sens * K_M_YAW;
    (degrees_per_pixel / degrees_per_count).max(1e-4)
}

/// 准星找色：在准星周围半径 `crosshair_search_radius` 的圆形区域内查找
/// 与目标颜色（每通道容差 `crosshair_color_tolerance`）匹配的像素，取离
/// 中心最近者；等距时取颜色最接近者。帧为 BGRA。
/// 返回帧坐标 (x, y)；未启用或没找到时返回 None。
pub fn find_crosshair_color(
    frame: &[u8],
    size: i32,
    center_x: f64,
    center_y: f64,
    cfg: &Config,
) -> Option<(f64, f64)> {
    if !cfg.crosshair_color_enabled || size <= 0 || frame.is_empty() {
        return None;
    }
    let radius = cfg.crosshair_search_radius.clamp(1, size / 2);
    let tolerance = cfg.crosshair_color_tolerance.clamp(0, 255);
    let min_x = (center_x.floor() as i32 - radius).max(0);
    let max_x = (center_x.ceil() as i32 + radius).min(size - 1);
    let min_y = (center_y.floor() as i32 - radius).max(0);
    let max_y = (center_y.ceil() as i32 + radius).min(size - 1);

    let mut best: Option<(f64, f64)> = None;
    let mut best_distance_sq = f64::MAX;
    let mut best_color_sq = i32::MAX;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let dx = x as f64 - center_x;
            let dy = y as f64 - center_y;
            let distance_sq = dx * dx + dy * dy;
            if distance_sq > (radius as f64) * (radius as f64) {
                continue;
            }
            let pixel = ((y as usize) * (size as usize) + (x as usize)) * 4;
            if pixel + 2 >= frame.len() {
                continue;
            }
            let db = frame[pixel] as i32 - cfg.crosshair_color_b;
            let dg = frame[pixel + 1] as i32 - cfg.crosshair_color_g;
            let dr = frame[pixel + 2] as i32 - cfg.crosshair_color_r;
            if dr.abs() > tolerance || dg.abs() > tolerance || db.abs() > tolerance {
                continue;
            }
            let color_sq = dr * dr + dg * dg + db * db;
            if distance_sq < best_distance_sq
                || (distance_sq == best_distance_sq && color_sq < best_color_sq)
            {
                best = Some((x as f64, y as f64));
                best_distance_sq = distance_sq;
                best_color_sq = color_sq;
            }
        }
    }
    best
}

/// 后座与旋转状态。逐字复现旧版语义，包括怪癖：
/// 后座计时只在“左键上升沿”启动（recoil_started_ 仅由左键上升沿设置），
/// 只按右键不产生后座补偿。旋转角在旧版中从不复位——旋转相位跨松开
/// 持续累积，本版保留该行为。
pub struct RecoilState {
    started_at: Option<Instant>,
    left_was_down: bool,
    spin_angle: f64,
    spin_last_updated: Option<Instant>,
}

impl RecoilState {
    pub fn new() -> Self {
        RecoilState {
            started_at: None,
            left_was_down: false,
            spin_angle: 0.0,
            spin_last_updated: None,
        }
    }

    /// 每帧调用一次：更新左键上升/下降沿状态，返回当前后座下压量
    /// （鼠标计数）。公式与旧版一致：
    ///   recoil_down = down × 已按住秒数 × (rate / 50)
    /// 其中 down = clamp(RECOIL_MANUAL_DOWN, 0, 50)，rate = clamp(1, 500)。
    pub fn update(&mut self, left_down: bool, right_down: bool, cfg: &Config, now: Instant) -> f64 {
        if left_down && !self.left_was_down {
            self.started_at = Some(now);
        } else if !left_down {
            self.started_at = None;
        }
        self.left_was_down = left_down;

        if left_down || right_down {
            if let Some(started) = self.started_at {
                let rate = cfg.recoil_manual_rate.clamp(1.0, 500.0);
                let down = cfg.recoil_manual_down.clamp(0.0, 50.0);
                let elapsed_ms = (now - started).as_secs_f64() * 1000.0;
                return down * elapsed_ms / 1000.0 * rate / 50.0;
            }
        }
        0.0
    }

    /// 旋转压枪偏移（px）。角度随时间推进：每秒圈数 = rate。
    /// 注意：返回值直接加进位移命令（不做 mupp 换算）——旧版单位怪癖，
    /// 保留以维持手感一致（见 README“与旧版的差异”）。
    pub fn spin(&mut self, cfg: &Config, now: Instant) -> (f64, f64) {
        let radius = cfg.recoil_spin_radius_px;
        let cps = cfg.recoil_manual_rate;
        let direction = if cfg.recoil_spin_counterclockwise {
            -1.0
        } else {
            1.0
        };
        if let Some(last) = self.spin_last_updated {
            let elapsed = (now - last).as_secs_f64();
            self.spin_angle += direction * elapsed * std::f64::consts::TAU * cps;
        }
        self.spin_last_updated = Some(now);
        (radius * self.spin_angle.cos(), radius * self.spin_angle.sin())
    }
}

impl Default for RecoilState {
    fn default() -> Self {
        Self::new()
    }
}

/// 瞄准移动决策：返回 (move_x, move_y)，单位鼠标计数（不含 key_strafe
/// 水平补偿——由引擎按旧版 submit_move 的方式叠加）。
///
/// 逐字复现旧版 apply_move 的四个分支：
/// - 有目标 + 触发 + 在 FOV 内 + 误差 > 2.5px：曲线 move = x/(x+c)·a，
///   方向 = 误差/|误差|，× mupp（Y 轴再乘 y_movement_scale）；
///   后座 > 0 且旋转启用时叠加旋转偏移，后座量加到 Y；
/// - 死区（≤ 2.5px）/ 无触发 / 超出 FOV / 无目标：只保留后座补偿，
///   否则返回 (0, 0)（引擎据此 submit 或 cancel）。
#[allow(clippy::too_many_arguments)]
pub fn compute_aim_move(
    cfg: &Config,
    mupp: f64,
    target: Option<&Candidate>,
    crosshair_x: f64,
    crosshair_y: f64,
    movement_trigger: bool,
    recoil_down: f64,
    fov_limit: f64,
    center_click_follow: bool,
    recoil: &mut RecoilState,
    now: Instant,
) -> (f64, f64) {
    // 死区：已贴近目标（2.5px 内）视为吸住，停止移动避免中心抖动；
    // 后座补偿仍然保留。
    const DEADZONE_PX: f64 = 2.5;

    if let Some(candidate) = target.filter(|_| movement_trigger) {
        let error_x = candidate.aim_x - crosshair_x;
        let error_y = candidate.aim_y - crosshair_y;
        let distance = error_x.hypot(error_y);
        let inside_fov = fov_limit <= 0.0 || distance <= fov_limit;

        if inside_fov && distance > DEADZONE_PX {
            // 代数有理函数：move = x/(x+c) × a。
            // a = 每轴最大移动量（px）；c = 曲线常数（误差达到 c 时移动量
            // 为其一半）。误差大时移动量趋近 a（天然限速防过冲），误差小
            // 时按比例平滑收敛（吸住中心）。
            // 中心左键跟随有独立的最大值 a（0 = 沿用普通 a）。
            let max_move = if center_click_follow && cfg.center_click_aim_max_move > 0.0 {
                cfg.center_click_aim_max_move
            } else {
                cfg.aim_max_move
            };
            let curve_c = cfg.aim_curve_c;
            let x = distance;
            let gain = if x + curve_c > 0.0 { x / (x + curve_c) } else { 0.0 };
            let mut move_x = 0.0;
            let mut move_y = 0.0;
            if x > 0.0 {
                let move_px = gain * max_move;
                move_x = (error_x / x) * move_px * mupp;
                move_y = (error_y / x) * move_px * mupp * cfg.y_movement_scale;
            }
            if recoil_down > 0.0 && cfg.recoil_spin_enabled {
                let (spin_x, spin_y) = recoil.spin(cfg, now);
                return (move_x + spin_x, move_y + spin_y + recoil_down);
            }
            return (move_x, move_y + recoil_down);
        }
    }

    // 无位移：只保留后座补偿，否则停。
    if recoil_down > 0.0 {
        if cfg.recoil_spin_enabled {
            let (spin_x, spin_y) = recoil.spin(cfg, now);
            return (spin_x, spin_y + recoil_down);
        }
        return (0.0, recoil_down);
    }
    (0.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mupp_is_positive_and_scales_with_sensitivity() {
        let base = apex_mouse_units_per_screen_pixel(1.2, 106.0, 2560, 1440);
        assert!(base > 0.0);
        // 灵敏度翻倍 → 每像素所需计数减半（近似，FOV 换算不变）。
        let doubled = apex_mouse_units_per_screen_pixel(2.4, 106.0, 2560, 1440);
        assert!((doubled - base / 2.0).abs() < 1e-9);
        // 下限保护。
        let huge = apex_mouse_units_per_screen_pixel(20.0, 179.0, 3840, 2160);
        assert!(huge >= 1e-4);
    }

    #[test]
    fn candidates_filter_and_map_coordinates() {
        let detections = vec![
            Detection { x1: 100.0, y1: 100.0, x2: 200.0, y2: 300.0, score: 0.9, class_id: 0 },
            Detection { x1: 0.0, y1: 0.0, x2: 50.0, y2: 50.0, score: 0.8, class_id: 1 },
        ];
        // coordinate_scale = 0.5（grab=320, model=640），post = (0.5, 0.25)。
        let candidates = build_candidates(&detections, 0, 0.5, 0.5, 0.25);
        assert_eq!(candidates.len(), 1);
        let candidate = &candidates[0];
        assert_eq!(candidate.width, 50.0);
        assert_eq!(candidate.height, 100.0);
        assert_eq!(candidate.center_x, 75.0);
        assert_eq!(candidate.center_y, 100.0);
        // aim = center + (post - 0.5) × size。
        assert_eq!(candidate.aim_x, 75.0);
        assert_eq!(candidate.aim_y, 100.0 + (0.25 - 0.5) * 100.0);
    }

    #[test]
    fn target_selection_strategies() {
        let candidates = vec![
            Candidate { center_x: 10.0, center_y: 0.0, width: 10.0, height: 10.0, aim_x: 10.0, aim_y: 0.0 },
            Candidate { center_x: 30.0, center_y: 0.0, width: 40.0, height: 40.0, aim_x: 30.0, aim_y: 0.0 },
        ];
        // nearest：离准星 (0,0) 最近 → 下标 0。
        assert_eq!(select_target(&candidates, 0.0, 0.0, false), Some(0));
        // largest：面积最大 → 下标 1。
        assert_eq!(select_target(&candidates, 0.0, 0.0, true), Some(1));
        assert_eq!(select_target(&[], 0.0, 0.0, false), None);
    }

    #[test]
    fn curve_converges_and_caps() {
        // move = x/(x+c)·a：x=c 时为一半，x→∞ 时趋近 a。
        let c: f64 = 96.0;
        let a: f64 = 24.0;
        let gain_at_c: f64 = c / (c + c);
        assert!((gain_at_c - 0.5f64).abs() < 1e-12f64);
        let gain_far: f64 = 1e9 / (1e9 + c);
        assert!(gain_far > 0.99999);
        assert!(gain_far * a <= a);
    }

    #[test]
    fn crosshair_color_finds_nearest_match() {
        let mut cfg = Config::default();
        cfg.crosshair_color_enabled = true;
        cfg.crosshair_color_r = 255;
        cfg.crosshair_color_g = 0;
        cfg.crosshair_color_b = 0;
        cfg.crosshair_color_tolerance = 10;
        cfg.crosshair_search_radius = 50;

        let size = 100i32;
        let mut frame = vec![0u8; (size * size * 4) as usize];
        // 在 (60, 55) 放一个红色像素（BGRA）。
        let pixel = ((55usize) * (size as usize) + 60) * 4;
        frame[pixel] = 0; // B
        frame[pixel + 1] = 0; // G
        frame[pixel + 2] = 255; // R
        frame[pixel + 3] = 255;
        // 在 (70, 55) 放一个较远的红色像素。
        let pixel2 = ((55usize) * (size as usize) + 70) * 4;
        frame[pixel2 + 2] = 250;

        let found = find_crosshair_color(&frame, size, 50.0, 50.0, &cfg);
        assert_eq!(found, Some((60.0, 55.0)));
    }

    #[test]
    fn crosshair_color_disabled_returns_none() {
        let cfg = Config::default(); // crosshair_color_enabled = false
        let frame = vec![0u8; 16];
        assert_eq!(find_crosshair_color(&frame, 2, 1.0, 1.0, &cfg), None);
    }
}