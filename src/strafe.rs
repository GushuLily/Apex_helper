//! 身法辅助（参照 Dragonw233/StrafeHelper 的技巧，实现刻意精简）：
//!
//! - **方向键来源**：解析游戏侧 `autoexec.cfg` 风格的绑定文件（`bind "o" "+forward"`），
//!   得到 8 个方向键（4 单 + 4 对角）与跳跃键；解析失败回退内建默认映射
//!   （W=O S=P A=K D=L，W+A=Y W+D=U S+A=I S+D=H，跳跃=J）。
//! - **SOCD（Snap Tap，后输入优先）**：同组相反方向键（W/S、A/D）同时按住时只
//!   输出最后按下的那个；关闭时两个都输出。
//! - **Lurch**：按住触发键期间按 down/gap 周期松开-按下当前方向键（连发变向）。
//! - **连跳**：按住跳跃键期间按周期脉冲 cfg 绑定的跳跃键。
//! - **变向优雅度**：每个 tick 对输出键集合做差分——松开旧键与按下新键在同一个
//!   事件批次里完成，无重叠、无额外间隙；对角优先用 cfg 的单键而非两键组合。

use std::path::Path;

use crate::config::Config;
use crate::hook::PressLog;

pub const VK_W: i32 = 0x57;
pub const VK_A: i32 = 0x41;
pub const VK_S: i32 = 0x53;
pub const VK_D: i32 = 0x44;

/// 方向位：前 / 后 / 左 / 右。
pub const DIR_F: i32 = 1;
pub const DIR_B: i32 = 2;
pub const DIR_L: i32 = 4;
pub const DIR_R: i32 = 8;

/// 8 方向 + 跳跃的 cfg 绑定键（VK）。0 = 该方向缺绑定（回退为两单键组合）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DirMap {
    pub forward: i32,
    pub backward: i32,
    pub left: i32,
    pub right: i32,
    pub jump: i32,
    /// 对角：前左 / 前右 / 后左 / 后右。
    pub diag: [i32; 4],
}

/// 内建默认映射（与仓库 autoexec.cfg 一致）。
pub fn default_dir_map() -> DirMap {
    DirMap {
        forward: 0x4F, // O
        backward: 0x50, // P
        left: 0x4B,   // K
        right: 0x4C, // L
        jump: 0x4A, // J
        diag: [0x59, 0x55, 0x49, 0x48], // Y U I H
    }
}

/// 解析 autoexec.cfg 风格绑定：`bind "o" "+forward"` / `bind "u" "+forward;+moveright;"`。
/// 至少需要前/后/左/右四个单方向绑定才算成功。
pub fn parse_cfg(path: &Path) -> Option<DirMap> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut map = DirMap::default();
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("bind") else {
            continue;
        };
        let (key, command) = parse_quoted_pair(rest)?;
        let vk = char_to_vk(&key)?;
        let mut bits = 0;
        let mut jump = false;
        for token in command.split(';') {
            let token = token.trim();
            match token.to_ascii_lowercase().as_str() {
                "+forward" => bits |= DIR_F,
                "+backward" => bits |= DIR_B,
                "+moveleft" => bits |= DIR_L,
                "+moveright" => bits |= DIR_R,
                "+jump" => jump = true,
                _ => {}
            }
        }
        if jump {
            map.jump = vk;
        }
        if bits == (DIR_F | DIR_L) {
            map.diag[0] = vk;
        } else if bits == (DIR_F | DIR_R) {
            map.diag[1] = vk;
        } else if bits == (DIR_B | DIR_L) {
            map.diag[2] = vk;
        } else if bits == (DIR_B | DIR_R) {
            map.diag[3] = vk;
        } else if bits == DIR_F {
            map.forward = vk;
        } else if bits == DIR_B {
            map.backward = vk;
        } else if bits == DIR_L {
            map.left = vk;
        } else if bits == DIR_R {
            map.right = vk;
        }
    }
    if map.forward == 0 || map.backward == 0 || map.left == 0 || map.right == 0 {
        return None;
    }
    Some(map)
}

/// 取字符串中第一对引号内的 key 与 command。
fn parse_quoted_pair(rest: &str) -> Option<(String, String)> {
    let (key, rest) = first_quoted(rest)?;
    let (command, _) = first_quoted(rest)?;
    Some((key, command))
}

fn first_quoted(text: &str) -> Option<(String, &str)> {
    let start = text.find('"')? + 1;
    let end = text[start..].find('"')? + start;
    Some((text[start..end].to_string(), &text[end + 1..]))
}

fn char_to_vk(key: &str) -> Option<i32> {
    let mut chars = key.chars();
    let single = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    if let Ok(vk) = key.parse::<u32>() {
        return Some(vk as i32);
    }
    Some(single.to_ascii_uppercase() as i32)
}

/// 连发相位状态机：down 相位按住、gap 相位松开。
struct Pulse {
    active: bool,
    down: bool,
    next: std::time::Instant,
}

impl Default for Pulse {
    fn default() -> Self {
        Pulse {
            active: false,
            down: false,
            next: std::time::Instant::now(),
        }
    }
}

impl Pulse {
    fn tick(&mut self, active: bool, now: std::time::Instant, down_ms: i32, gap_ms: i32) -> bool {
        if !active {
            self.active = false;
            self.down = false;
            return false;
        }
        if !self.active {
            self.active = true;
            self.down = true;
            self.next = now + std::time::Duration::from_millis(down_ms as u64);
            return true;
        }
        if now >= self.next {
            self.down = !self.down;
            self.next = now
                + std::time::Duration::from_millis(if self.down { down_ms } else { gap_ms } as u64);
        }
        self.down
    }
}

/// 输出键集合的当前持有状态（用于差分与退出时释放）。
#[derive(Default)]
pub struct State {
    out: Vec<i32>,
    lurch: Pulse,
    jump: Pulse,
}

/// 一个 tick：按物理按键 + SOCD + 连发相位算出目标键集合，与上次输出做差分
/// （松旧按新同批）。`emit` 负责真正发键（sendinput 或 kmnet）。
pub fn update(
    state: &mut State,
    press: &PressLog,
    cfg: &Config,
    map: &DirMap,
    emit: &dyn Fn(i32, bool),
    now: std::time::Instant,
) {
    let mut want: Vec<i32> = Vec::new();
    if cfg.strafe_enabled {
        let w = press.is_down(VK_W);
        let s = press.is_down(VK_S);
        let a = press.is_down(VK_A);
        let d = press.is_down(VK_D);
        // SOCD：同组相反键同时按住时只取最后按下的。
        let (fwd, bwd) = if w && s {
            match press.last_of(&[VK_W, VK_S]) {
                Some(vk) if vk == VK_W => (true, false),
                Some(_) => (false, true),
                _ => (true, true),
            }
        } else {
            (w, s)
        };
        let (left, right) = if a && d {
            match press.last_of(&[VK_A, VK_D]) {
                Some(vk) if vk == VK_A => (true, false),
                Some(_) => (false, true),
                _ => (true, true),
            }
        } else {
            (a, d)
        };
        let bits = i32::from(fwd) * DIR_F
            + i32::from(bwd) * DIR_B
            + i32::from(left) * DIR_L
            + i32::from(right) * DIR_R;

        let lurch_on = cfg.strafe_lurch_enabled
            && press.is_down(crate::keys::key_name_to_vk(&cfg.strafe_lurch_trigger));
        let jump_on = cfg.strafe_turbo_jump_enabled
            && press.is_down(crate::keys::key_name_to_vk(&cfg.strafe_turbo_jump_key));
        let lurch_phase = state.lurch.tick(lurch_on, now, cfg.strafe_lurch_down_ms, cfg.strafe_lurch_gap_ms);
        let jump_phase = state.jump.tick(jump_on, now, cfg.strafe_turbo_jump_down_ms, cfg.strafe_turbo_jump_gap_ms);

        // 方向键：Lurch 松开相位期间清空；对角优先用 cfg 单键。
        if bits != 0 && lurch_phase {
            push_direction(&mut want, bits, map);
        }
        if jump_phase && map.jump != 0 {
            want.push(map.jump);
        }
    }
    // 差分：松旧按新在同一批次。
    for key in state.out.iter().filter(|k| !want.contains(k)) {
        emit(*key, false);
    }
    for key in want.iter().filter(|k| !state.out.contains(k)) {
        emit(*key, true);
    }
    state.out = want;
}

fn push_direction(want: &mut Vec<i32>, bits: i32, map: &DirMap) {
    let forward = bits & DIR_F != 0;
    let backward = bits & DIR_B != 0;
    let left = bits & DIR_L != 0;
    let right = bits & DIR_R != 0;
    if forward && left {
        push_diag_or_singles(want, map.diag[0], map.forward, map.left);
    } else if forward && right {
        push_diag_or_singles(want, map.diag[1], map.forward, map.right);
    } else if backward && left {
        push_diag_or_singles(want, map.diag[2], map.backward, map.left);
    } else if backward && right {
        push_diag_or_singles(want, map.diag[3], map.backward, map.right);
    } else {
        if forward {
            want.push(map.forward);
        }
        if backward {
            want.push(map.backward);
        }
        if left {
            want.push(map.left);
        }
        if right {
            want.push(map.right);
        }
    }
}

fn push_diag_or_singles(want: &mut Vec<i32>, diag: i32, a: i32, b: i32) {
    if diag != 0 {
        want.push(diag);
    } else {
        want.push(a);
        want.push(b);
    }
}

/// 退出时释放全部仍持有的输出键。
pub fn release_all(state: &mut State, emit: &dyn Fn(i32, bool)) {
    for key in state.out.drain(..) {
        emit(key, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parse_cfg_reads_eight_directions_and_jump() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("_scratch_strafe_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("autoexec.cfg");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(file, "bind \"j\" \"+jump\"").unwrap();
        writeln!(file, "bind \"o\" \"+forward\"").unwrap();
        writeln!(file, "bind \"p\" \"+backward\"").unwrap();
        writeln!(file, "bind \"k\" \"+moveleft\"").unwrap();
        writeln!(file, "bind \"l\" \"+moveright\"").unwrap();
        writeln!(file, "bind \"u\" \"+forward;+moveright;\"").unwrap();
        writeln!(file, "bind \"y\" \"+forward;+moveleft;\"").unwrap();
        writeln!(file, "bind \"i\" \"+backward;+moveleft;\"").unwrap();
        writeln!(file, "bind \"h\" \"+backward;+moveright;\"").unwrap();
        drop(file);
        let map = parse_cfg(&path).expect("解析成功");
        assert_eq!(map.forward, 0x4F);
        assert_eq!(map.jump, 0x4A);
        assert_eq!(map.diag[1], 0x55); // 前右 = U
        assert_eq!(map.diag[3], 0x48); // 后右 = H
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn parse_cfg_rejects_incomplete_bindings() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("_scratch_strafe_test2");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("autoexec.cfg");
        std::fs::write(&path, "bind \"j\" \"+jump\"\nbind \"o\" \"+forward\"\n").unwrap();
        assert!(parse_cfg(&path).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn default_map_matches_workspace_cfg() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("autoexec.cfg");
        if let Some(parsed) = parse_cfg(&path) {
            assert_eq!(parsed, default_dir_map());
        }
    }
}
