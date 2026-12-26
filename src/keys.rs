//! 按键/鼠标按钮名 → Windows 虚拟键码（VK）。
//!
//! 常量直接硬编码，使本模块不依赖 windows crate，可独立单元测试。
//! 名称语法与旧版 key_map 一致：
//! - 鼠标按钮：left / right / side1 / side2（none 或空 = 无）
//! - 键盘：单字符 A-Z / 0-9；SPACE、CTRL/CONTROL/LCONTROL/LCTRL、
//!   SHIFT/LSHIFT、ALT/LALT、GRAVE、F1-F12。
//!
//! 常量表是完整的 VK 参考（对应旧版 key_map）；名称解析器只用到其中一部分，
//! 模块级 allow(dead_code) 免除“参考表条目未被读取”的警告。
#![allow(dead_code)]

pub const VK_LBUTTON: i32 = 0x01;
pub const VK_RBUTTON: i32 = 0x02;
pub const VK_MBUTTON: i32 = 0x04;
pub const VK_XBUTTON1: i32 = 0x05;
pub const VK_XBUTTON2: i32 = 0x06;
pub const VK_BACK: i32 = 0x08;
pub const VK_TAB: i32 = 0x09;
pub const VK_CLEAR: i32 = 0x0C;
pub const VK_RETURN: i32 = 0x0D;
pub const VK_SHIFT: i32 = 0x10;
pub const VK_CONTROL: i32 = 0x11;
pub const VK_MENU: i32 = 0x12;
pub const VK_PAUSE: i32 = 0x13;
pub const VK_CAPITAL: i32 = 0x14;
pub const VK_ESCAPE: i32 = 0x1B;
pub const VK_SPACE: i32 = 0x20;
pub const VK_PRIOR: i32 = 0x21;
pub const VK_NEXT: i32 = 0x22;
pub const VK_END: i32 = 0x23;
pub const VK_HOME: i32 = 0x24;
pub const VK_LEFT: i32 = 0x25;
pub const VK_UP: i32 = 0x26;
pub const VK_RIGHT: i32 = 0x27;
pub const VK_DOWN: i32 = 0x28;
pub const VK_SNAPSHOT: i32 = 0x2C;
pub const VK_INSERT: i32 = 0x2D;
pub const VK_DELETE: i32 = 0x2E;
pub const VK_LWIN: i32 = 0x5B;
pub const VK_RWIN: i32 = 0x5C;
pub const VK_NUMPAD0: i32 = 0x60;
pub const VK_F1: i32 = 0x70;
pub const VK_OEM_1: i32 = 0xBA;
pub const VK_OEM_PLUS: i32 = 0xBB;
pub const VK_OEM_COMMA: i32 = 0xBC;
pub const VK_OEM_MINUS: i32 = 0xBD;
pub const VK_OEM_PERIOD: i32 = 0xBE;
pub const VK_OEM_2: i32 = 0xBF;
pub const VK_OEM_3: i32 = 0xC0;
pub const VK_OEM_4: i32 = 0xDB;
pub const VK_OEM_5: i32 = 0xDC;
pub const VK_OEM_6: i32 = 0xDD;
pub const VK_OEM_7: i32 = 0xDE;
pub const VK_OEM_8: i32 = 0xDF;
pub const VK_OEM_102: i32 = 0xE2;
pub const VK_LSHIFT: i32 = 0xA0;
pub const VK_RSHIFT: i32 = 0xA1;
pub const VK_LCONTROL: i32 = 0xA2;
pub const VK_RCONTROL: i32 = 0xA3;
pub const VK_LMENU: i32 = 0xA4;
pub const VK_RMENU: i32 = 0xA5;

/// 鼠标按钮名 → VK。未知或 "none" 返回 0。
pub fn mouse_button_vk(button: &str) -> i32 {
    match button {
        "" | "none" => 0,
        "left" => VK_LBUTTON,
        "right" => VK_RBUTTON,
        "side1" => VK_XBUTTON1,
        "side2" => VK_XBUTTON2,
        _ => 0,
    }
}

/// 按键名 → VK。未知返回 0。
pub fn key_name_to_vk(key: &str) -> i32 {
    let trimmed = key.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return 0;
    }
    let upper = trimmed.to_ascii_uppercase();
    let mut chars = upper.chars();
    if let (Some(first), None) = (chars.next(), chars.next()) {
        if first.is_ascii_uppercase() || first.is_ascii_digit() {
            return first as i32;
        }
        return 0;
    }
    match upper.as_str() {
        "SPACE" => VK_SPACE,
        "CTRL" | "CONTROL" | "LCONTROL" | "LCTRL" => VK_LCONTROL,
        "SHIFT" | "LSHIFT" => VK_LSHIFT,
        "ALT" | "LALT" => VK_LMENU,
        "GRAVE" => VK_OEM_3,
        _ => {
            if let Some(number) = upper.strip_prefix('F') {
                if let Ok(value) = number.parse::<u32>() {
                    if (1..=12).contains(&value) {
                        return VK_F1 + value as i32 - 1;
                    }
                }
            }
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_button_names() {
        assert_eq!(mouse_button_vk("left"), VK_LBUTTON);
        assert_eq!(mouse_button_vk("right"), VK_RBUTTON);
        assert_eq!(mouse_button_vk("side1"), VK_XBUTTON1);
        assert_eq!(mouse_button_vk("side2"), VK_XBUTTON2);
        assert_eq!(mouse_button_vk("none"), 0);
        assert_eq!(mouse_button_vk(""), 0);
        assert_eq!(mouse_button_vk("wheel"), 0);
    }

    #[test]
    fn single_character_keys() {
        assert_eq!(key_name_to_vk("a"), 0x41);
        assert_eq!(key_name_to_vk("A"), 0x41);
        assert_eq!(key_name_to_vk("z"), 0x5A);
        assert_eq!(key_name_to_vk("9"), 0x39);
        assert_eq!(key_name_to_vk("`"), 0); // 与旧版一致：仅 GRAVE 名称可用
    }

    #[test]
    fn named_keys() {
        assert_eq!(key_name_to_vk("SPACE"), VK_SPACE);
        assert_eq!(key_name_to_vk("space"), VK_SPACE);
        assert_eq!(key_name_to_vk("CTRL"), VK_LCONTROL);
        assert_eq!(key_name_to_vk("control"), VK_LCONTROL);
        assert_eq!(key_name_to_vk("SHIFT"), VK_LSHIFT);
        assert_eq!(key_name_to_vk("ALT"), VK_LMENU);
        assert_eq!(key_name_to_vk("GRAVE"), VK_OEM_3);
        assert_eq!(key_name_to_vk("F1"), VK_F1);
        assert_eq!(key_name_to_vk("F12"), 0x7B);
        assert_eq!(key_name_to_vk("F13"), 0);
        assert_eq!(key_name_to_vk("F0"), 0);
    }

    #[test]
    fn empty_and_none() {
        assert_eq!(key_name_to_vk(""), 0);
        assert_eq!(key_name_to_vk("none"), 0);
        assert_eq!(key_name_to_vk("NONE"), 0);
    }
}
