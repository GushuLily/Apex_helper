//! 瞄准决策核心。
//!
//! 第一性原理分工：本模块只含“纯决策”——坐标换算、选靶、吸附曲线。
//! 所有 I/O（抓屏、推理、鼠标输出）都在别的模块，因此这里的每个公式
//! 都可以直接单元测试。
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

/// 瞄准移动决策：返回 (move_x, move_y)，单位鼠标计数（不含 key_strafe
/// 水平补偿——由引擎按旧版 submit_move 的方式叠加）。
///
/// 吸附模型（用户指定：离目标越近越吸附、越远越不吸附）：
///   gain(dist) = range / (dist + range)   —— 双曲衰减，单调递减；
///   move_px = gain × AIM_STICK_MAX        —— dist=0 时取满值（强吸附），
///                                            dist=range 时减半，越远越弱；
///   方向 = 误差/|误差|，× mupp（Y 轴再乘 y_movement_scale）。
/// 死区（≤ 2.5px）内视为已吸住，停止移动避免中心抖动。
/// 死区 / 无触发 / 超出 FOV / 无目标 → (0, 0)（引擎据此 submit 或 cancel）。
pub fn compute_aim_move(
    cfg: &Config,
    mupp: f64,
    target: Option<&Candidate>,
    crosshair_x: f64,
    crosshair_y: f64,
    movement_trigger: bool,
    fov_limit: f64,
) -> (f64, f64) {
    const DEADZONE_PX: f64 = 2.5;

    if let Some(candidate) = target.filter(|_| movement_trigger) {
        let error_x = candidate.aim_x - crosshair_x;
        let error_y = candidate.aim_y - crosshair_y;
        let distance = error_x.hypot(error_y);
        let inside_fov = fov_limit <= 0.0 || distance <= fov_limit;

        if inside_fov && distance > DEADZONE_PX {
            let range = cfg.aim_stick_range;
            let gain = if distance + range > 0.0 {
                range / (distance + range)
            } else {
                0.0
            };
            let move_px = gain * cfg.aim_stick_max;
            let move_x = (error_x / distance) * move_px * mupp;
            let move_y = (error_y / distance) * move_px * mupp * cfg.y_movement_scale;
            return (move_x, move_y);
        }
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
    fn stickiness_is_stronger_near_and_weaker_far() {
        // gain(dist) = range/(dist+range)：dist=0 取满值、dist=range 减半、
        // 越远越弱 —— 即“离目标越近越吸附，越远越不吸附”。
        let cfg = Config::default(); // aim_stick_max=24, aim_stick_range=96
        let candidate = |d: f64| Candidate {
            center_x: d,
            center_y: 0.0,
            width: 10.0,
            height: 10.0,
            aim_x: d,
            aim_y: 0.0,
        };
        let move_at = |d: f64| {
            let c = candidate(d);
            compute_aim_move(&cfg, 1.0, Some(&c), 0.0, 0.0, true, 0.0).0
        };
        // dist = range 时恰为一半：24 × 96/192 = 12。
        assert!((move_at(96.0) - 12.0).abs() < 1e-9);
        // 单调衰减：越近吸附越强。
        assert!(move_at(10.0) > move_at(100.0));
        assert!(move_at(100.0) > move_at(1000.0));
        // 方向指向目标（正误差 → 正移动）。
        assert!(move_at(50.0) > 0.0);
        // 死区：2.5px 内视为已吸住，不再移动。
        assert_eq!(move_at(1.0), 0.0);
        // 无触发 → 不动。
        let c = candidate(50.0);
        assert_eq!(
            compute_aim_move(&cfg, 1.0, Some(&c), 0.0, 0.0, false, 0.0),
            (0.0, 0.0)
        );
    }
}
