//! kmBoxNet 后端：官方 C++ SDK UDP 协议的第一性原理重实现。
//!
//! 协议要点（从 legacy/c++_demo/NetConfig/kmboxNet.cpp 提取）：
//! - 命令头 cmd_head_t（16 字节，小端）：
//!   { mac: u32, rand: u32, indexpts: u32（序号）, cmd: u32 }
//! - 鼠标载荷 soft_mouse_t（56 字节，14 个小端 i32）：
//!   { button: i32, x: i32, y: i32, wheel: i32, point: [i32; 10] }
//!   button 位：bit0=左键 bit1=右键 bit2=中键 bit3=侧键1 bit4=侧键2，
//!   是持久状态——每个包都携带完整当前值；mouse_move 发送后 x/y 清零。
//! - 每条命令 = sendto → 等待盒子回包。官方 SDK 的判据是“只要收到任何
//!   回包就算成功”（NetRxReturnHandle 无条件返回成功）。本实现保留该
//!   语义：命令回包超时只警告一次（不报错），握手超时则明确报错
//!   （相对旧版的静默成功，便于排查网络/地址问题）。
//! - mac：4 字节十六进制字符串（如 "B1D97019"）→ u32（大端字节序）；
//!   XXTEA 加密密钥就是这 4 个字节。
//! - 加密包（KMNET_ENCRYPTED=true）：头+载荷拷入 128 字节零缓冲区，
//!   整包 XXTEA 加密后发送 128 字节（防抓包特征）。
//! - monitor（kmnet 模式）：发送 cmd_monitor（rand = port | 0xaa55<<16），
//!   盒子把物理键鼠状态推送到本机监听端口；包前 4 字节是按键位掩码。
//!   初始化顺序与官方客户端一致：monitor → unmask_all。
//! - 侧键1/侧键2 复用 cmd_mouse_right（SDK 怪癖，以 button 位区分）——保留。
//!
//! 并发：所有“发送+等回包”经一把互斥锁串行化（对应官方 SDK 的全局
//! busy 互斥量），避免 UDP 半双工来回包串扰。

use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::config::Config;
use crate::output::{win32_key_down, BackendError, MouseBackend};

pub const CMD_CONNECT: u32 = 0xAF3C_2828;
pub const CMD_MOUSE_MOVE: u32 = 0xAEDE_7345;
pub const CMD_MOUSE_LEFT: u32 = 0x9823_AE8D;
// 以下命令常量是协议参考条目（当前后端未用到中键/右键/滚轮命令）。
#[allow(dead_code)]
pub const CMD_MOUSE_MIDDLE: u32 = 0x97A3_AE8D;
#[allow(dead_code)]
pub const CMD_MOUSE_RIGHT: u32 = 0x238D_8212;
#[allow(dead_code)]
pub const CMD_MOUSE_WHEEL: u32 = 0xFFEE_AD38;
pub const CMD_MONITOR: u32 = 0x2738_8020;
pub const CMD_UNMASK_ALL: u32 = 0x2334_4343;

pub const BTN_LEFT: u32 = 0x01;
pub const BTN_RIGHT: u32 = 0x02;
#[allow(dead_code)]
pub const BTN_MIDDLE: u32 = 0x04;
pub const BTN_SIDE1: u32 = 0x08;
pub const BTN_SIDE2: u32 = 0x10;

/// 命令回包等待上限。官方 SDK 约 3 秒；这里 1 秒已远超局域网往返。
const REPLY_TIMEOUT: Duration = Duration::from_secs(1);
/// 加密包固定长度。
const ENCRYPTED_PACKET_LEN: usize = 128;
/// 普通包长度：头 16 + 鼠标 56。
const PLAIN_PACKET_LEN: usize = 72;

/// soft_mouse_t：56 字节鼠标载荷。
#[derive(Clone, Copy)]
struct SoftMouse {
    button: i32,
    x: i32,
    y: i32,
    wheel: i32,
}

impl SoftMouse {
    fn to_bytes(&self) -> [u8; 56] {
        let mut buf = [0u8; 56];
        let words: [i32; 14] = [
            self.button,
            self.x,
            self.y,
            self.wheel,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        for (index, word) in words.iter().enumerate() {
            buf[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        buf
    }
}

/// 持续鼠标状态（按键位与滚轮逐包携带，与官方 SDK 的全局 softmouse 一致）。
#[derive(Default)]
struct MouseState {
    button_bits: u32,
    wheel: i32,
}

/// 随机数：splitmix32 风格混淆器，种子来自当前时间纳秒。
/// 盒子的 indexpts/rand 仅用于诊断与 monitor 识别，不要求密码学质量。
struct Rng(AtomicU32);

impl Rng {
    fn seeded() -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u32)
            .unwrap_or(0x2545_F491);
        Rng(AtomicU32::new(seed ^ 0x5A17_CCBB))
    }

    fn next_u32(&self) -> u32 {
        let mut x = self.0.fetch_add(0x9E37_79B9, Ordering::Relaxed);
        x = (x ^ (x >> 16)).wrapping_mul(0x21F0_AAAD);
        x = (x ^ (x >> 13)).wrapping_mul(0x735A_2D97);
        x ^ (x >> 16)
    }
}

/// StrToHex(mac, 4)：取前 4 字节十六进制 → u32（大端字节序，与官方 SDK
/// 的 pbDest[i] = s1*16+s2 逐字节拼装一致）。
fn parse_mac(text: &str) -> Result<u32, BackendError> {
    let hex: String = text
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .take(8)
        .collect();
    if hex.len() < 8 {
        return Err(BackendError(format!(
            "KMNET_MAC 需要 4 字节十六进制（如 B1D97019），得到 {text:?}"
        )));
    }
    let mut mac = 0u32;
    for index in 0..4 {
        let byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16)
            .map_err(|e| BackendError(format!("KMNET_MAC 解析失败：{e}")))?;
        mac = (mac << 8) | byte as u32;
    }
    Ok(mac)
}

/// XXTEA（32×u32、6 轮、delta=0x9E3779B9），逐字移植 legacy my_enc.cpp。
///
/// 注意 C 运算符优先级：`+` 绑定紧于 `^`，即
///   v[i] += ((z>>5 ^ y<<2) + (y>>3 ^ z<<4)) ^ ((sum ^ y) + (key[(i&3)^e] ^ z))
/// 其中两个括号内是加法、整体再异或。Rust 里方法调用绑定最紧、`^` 最低，
/// 因此下面的表达式结构与 C 完全一致。
fn xxtea_encrypt(buf: &mut [u8; ENCRYPTED_PACKET_LEN], key: &[u32; 4]) {
    const DELTA: u32 = 0x9E37_79B9;
    const ROUNDS: u32 = 6;
    const N: usize = 32;

    let mut v = [0u32; N];
    for index in 0..N {
        v[index] =
            u32::from_le_bytes(buf[index * 4..index * 4 + 4].try_into().unwrap());
    }

    let mut sum = 0u32;
    let mut z = v[N - 1];
    for _ in 0..ROUNDS {
        sum = sum.wrapping_add(DELTA);
        let e = ((sum >> 2) & 3) as usize;
        for i in 0..N - 1 {
            let y = v[i + 1];
            let mixed = ((z >> 5) ^ (y << 2)).wrapping_add((y >> 3) ^ (z << 4))
                ^ ((sum ^ y).wrapping_add(key[(i & 3) ^ e] ^ z));
            v[i] = v[i].wrapping_add(mixed);
            z = v[i];
        }
        // C 版循环结束后 a6 == 31，再用同一表达式处理最后一对（y = v[0]，
        // key 下标 (31 & 3) ^ e = 3 ^ e）。
        let y = v[0];
        let mixed = ((z >> 5) ^ (y << 2)).wrapping_add((y >> 3) ^ (z << 4))
            ^ ((sum ^ y).wrapping_add(key[(31 & 3) ^ e] ^ z));
        v[N - 1] = v[N - 1].wrapping_add(mixed);
        z = v[N - 1];
    }

    for index in 0..N {
        buf[index * 4..index * 4 + 4].copy_from_slice(&v[index].to_le_bytes());
    }
}

struct Monitor {
    state: Arc<AtomicU32>,
}

pub struct KmNetBackend {
    socket: UdpSocket,
    addr: SocketAddr,
    /// 串行化“发送 + 等回包”（对应官方 SDK 的全局 busy 互斥量）。
    bus: Mutex<()>,
    mac: u32,
    key: [u32; 4],
    rng: Rng,
    seq: AtomicU32,
    state: Mutex<MouseState>,
    encrypted: bool,
    monitor_enabled: bool,
    monitor: Mutex<Option<Monitor>>,
    warned_timeout: AtomicBool,
    /// 供 click() 的脱离线程回用自身（kmNet 的 C API 是全局函数式，
    /// 这里用 Weak 自引用来等价实现）。
    self_ref: Mutex<Option<Weak<KmNetBackend>>>,
}

impl KmNetBackend {
    /// 建立连接：创建 socket → 握手（cmd_connect）→（可选）启动 monitor
    /// 并 unmask_all。返回 Arc<Self>（click 的脱离线程需要自引用）。
    pub fn connect(cfg: &Config, monitor_enabled: bool) -> Result<Arc<Self>, BackendError> {
        let ip = cfg.kmnet_ip.trim();
        let port = cfg.kmnet_port.trim();
        let addr: SocketAddr = format!("{ip}:{port}").parse().map_err(|e| {
            BackendError(format!("KMNET_IP/KMNET_PORT 非法（{ip}:{port}）：{e}"))
        })?;

        let socket = UdpSocket::bind("0.0.0.0:0")
            .map_err(|e| BackendError(format!("kmNet socket 绑定失败：{e}")))?;
        socket
            .set_read_timeout(Some(REPLY_TIMEOUT))
            .map_err(|e| BackendError(format!("kmNet 读超时设置失败：{e}")))?;

        let mac = parse_mac(&cfg.kmnet_mac)?;
        let key = [
            (mac >> 24) & 0xFF,
            (mac >> 16) & 0xFF,
            (mac >> 8) & 0xFF,
            mac & 0xFF,
        ];

        let me = Arc::new(KmNetBackend {
            socket,
            addr,
            bus: Mutex::new(()),
            mac,
            key,
            rng: Rng::seeded(),
            seq: AtomicU32::new(0),
            state: Mutex::new(MouseState::default()),
            encrypted: cfg.kmnet_encrypted,
            monitor_enabled,
            monitor: Mutex::new(None),
            warned_timeout: AtomicBool::new(false),
            self_ref: Mutex::new(None),
        });
        *me.self_ref.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&me));

        // 握手：cmd_connect（仅头 16 字节，indexpts=0，与官方 init 一致）。
        me.send_packet(CMD_CONNECT, 0, None)?;
        me.recv_reply(true)?;

        if monitor_enabled {
            let monitor_port = if cfg.kmnet_monitor_port > 0 {
                cfg.kmnet_monitor_port
            } else {
                // 随机 1000..=3000（旧版由 protected_settings 提供随机数）。
                (1000 + me.rng.next_u32() % 2001) as u16
            };
            me.start_monitor(monitor_port)?;
        }

        Ok(me)
    }

    /// 发送一条命令：头（16B）[+ 鼠标载荷（56B）]。加密时填充到 128B
    /// 并整包 XXTEA。调用者必须已持有 bus 锁。
    fn send_packet(
        &self,
        cmd: u32,
        indexpts: u32,
        mouse: Option<&SoftMouse>,
    ) -> Result<(), BackendError> {
        let mut head = [0u8; 16];
        head[0..4].copy_from_slice(&self.mac.to_le_bytes());
        let rand = self.rng.next_u32();
        head[4..8].copy_from_slice(&rand.to_le_bytes());
        head[8..12].copy_from_slice(&indexpts.to_le_bytes());
        head[12..16].copy_from_slice(&cmd.to_le_bytes());

        if self.encrypted {
            let mut buf = [0u8; ENCRYPTED_PACKET_LEN];
            buf[0..16].copy_from_slice(&head);
            if let Some(mouse) = mouse {
                buf[16..72].copy_from_slice(&mouse.to_bytes());
            }
            xxtea_encrypt(&mut buf, &self.key);
            self.socket.send_to(&buf, self.addr)?;
        } else if let Some(mouse) = mouse {
            let mut pkt = [0u8; PLAIN_PACKET_LEN];
            pkt[0..16].copy_from_slice(&head);
            pkt[16..72].copy_from_slice(&mouse.to_bytes());
            self.socket.send_to(&pkt, self.addr)?;
        } else {
            self.socket.send_to(&head, self.addr)?;
        }
        Ok(())
    }

    /// 锁住总线 → 发送 → 等回包。所有对外命令的唯一入口。
    fn send_command(&self, cmd: u32, mouse: Option<&SoftMouse>) -> Result<(), BackendError> {
        let _guard = self.bus.lock().unwrap_or_else(|e| e.into_inner());
        let indexpts = self.seq.fetch_add(1, Ordering::Relaxed);
        self.send_packet(cmd, indexpts, mouse)?;
        self.recv_reply(false)?;
        Ok(())
    }

    /// 等待回包。`fatal = true`（仅握手）时超时即报错；否则只警告一次
    /// （官方 SDK 语义：只要收到任何回包就算成功）。
    fn recv_reply(&self, fatal: bool) -> Result<(), BackendError> {
        let mut buf = [0u8; 1024];
        match self.socket.recv_from(&mut buf) {
            Ok(_) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::TimedOut => {
                if fatal {
                    return Err(BackendError(format!(
                        "kmNet 握手超时（{}）：盒子没有回包——检查 KMNET_IP/KMNET_PORT 与设备电源",
                        self.addr
                    )));
                }
                if !self.warned_timeout.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "kmNet: {} 回包超时（后续超时不再重复提示）",
                        self.addr
                    );
                }
                Ok(())
            }
            Err(error) => Err(BackendError(format!("kmNet 接收失败：{error}"))),
        }
    }

    /// 启动物理键鼠监控：告知盒子监听端口 → 本机绑定并收推送（脱离线程，
    /// 随进程退出）→ unmask_all。顺序与官方客户端初始化一致。
    fn start_monitor(&self, port: u16) -> Result<(), BackendError> {
        {
            let _guard = self.bus.lock().unwrap_or_else(|e| e.into_inner());
            let mut head = [0u8; 16];
            head[0..4].copy_from_slice(&self.mac.to_le_bytes());
            // rand = port | 0xaa55 << 16（官方协议编码）。
            head[4..8].copy_from_slice(&((port as u32) | (0xAA55 << 16)).to_le_bytes());
            head[8..12].copy_from_slice(&0u32.to_le_bytes());
            head[12..16].copy_from_slice(&CMD_MONITOR.to_le_bytes());
            self.socket.send_to(&head, self.addr)?;
            self.recv_reply(false)?;
        }

        let listener = UdpSocket::bind(("0.0.0.0", port)).map_err(|e| {
            BackendError(format!("kmNet monitor 绑定 0.0.0.0:{port} 失败：{e}"))
        })?;
        let state = Arc::new(AtomicU32::new(0));
        let monitor_state = Arc::clone(&state);
        std::thread::Builder::new()
            .name("kmnet-monitor".to_string())
            .spawn(move || {
                let mut buf = [0u8; 1024];
                loop {
                    match listener.recv_from(&mut buf) {
                        Ok((received, _)) if received >= 4 => {
                            let bits = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                            monitor_state.store(bits, Ordering::Relaxed);
                        }
                        Ok(_) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| BackendError(format!("kmNet monitor 线程启动失败：{e}")))?;

        *self.monitor.lock().unwrap_or_else(|e| e.into_inner()) = Some(Monitor { state });
        eprintln!("kmNet: monitor 监听 0.0.0.0:{port}");

        // unmask_all：解除全部按键屏蔽（官方客户端初始化同款）。
        self.send_command(CMD_UNMASK_ALL, None)?;
        Ok(())
    }

    fn set_button(&self, bit: u32, cmd: u32, down: bool) -> Result<(), BackendError> {
        let mouse = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if down {
                state.button_bits |= bit;
            } else {
                state.button_bits &= !bit;
            }
            SoftMouse {
                button: state.button_bits as i32,
                x: 0,
                y: 0,
                wheel: state.wheel,
            }
        };
        self.send_command(cmd, Some(&mouse))
    }
}

impl MouseBackend for KmNetBackend {
    fn move_delta(&self, dx: i32, dy: i32) -> Result<(), BackendError> {
        // 官方协议坐标为 signed short（移动线程已夹紧 ±32767，这里双保险）。
        let dx = dx.clamp(-32768, 32767);
        let dy = dy.clamp(-32768, 32767);
        let mouse = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            SoftMouse {
                button: state.button_bits as i32,
                x: dx,
                y: dy,
                wheel: state.wheel,
            }
        };
        self.send_command(CMD_MOUSE_MOVE, Some(&mouse))
    }

    fn set_left(&self, down: bool) -> Result<(), BackendError> {
        self.set_button(BTN_LEFT, CMD_MOUSE_LEFT, down)
    }

    fn click(&self, hold_ms: u32) {
        let hold = hold_ms.clamp(1, 500);
        let Some(me) = self
            .self_ref
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
            .and_then(|weak| weak.upgrade())
        else {
            return;
        };
        // 脱离线程：按下 → 保持 → 释放（与旧版一致，不阻塞调用者）。
        std::thread::Builder::new()
            .name("kmnet-click".to_string())
            .spawn(move || {
                let _ = me.set_button(BTN_LEFT, CMD_MOUSE_LEFT, true);
                std::thread::sleep(Duration::from_millis(hold as u64));
                let _ = me.set_button(BTN_LEFT, CMD_MOUSE_LEFT, false);
            })
            .ok();
    }

    fn button_down(&self, button: &str) -> bool {
        let vk = crate::keys::mouse_button_vk(button);
        if !self.monitor_enabled {
            // hybrid：触发键只读本机 Win32。
            return win32_key_down(vk);
        }
        if button.is_empty() || button == "none" {
            return false;
        }
        let bit = match button {
            "left" => BTN_LEFT,
            "right" => BTN_RIGHT,
            "side1" => BTN_SIDE1,
            "side2" => BTN_SIDE2,
            _ => return win32_key_down(vk),
        };
        let monitor_down = self
            .monitor
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|m| m.state.load(Ordering::Relaxed)))
            .map(|bits| bits & bit != 0)
            .unwrap_or(false);
        // 部分固件/端口配置下移动命令正常但 monitor 不上报按键；
        // Win32 兜底读触发键（与旧版一致）。
        monitor_down || win32_key_down(vk)
    }

    fn name(&self) -> &'static str {
        if self.monitor_enabled {
            "kmNet"
        } else {
            "kmNet+Win32"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mac_parsing_matches_sdk_layout() {
        // "B1D97019" → 0xB1D97019（大端拼装）。
        assert_eq!(parse_mac("B1D97019").unwrap(), 0xB1D9_7019);
        // 大小写不敏感、容忍空格/冒号以外的干扰字符。
        assert_eq!(parse_mac("b1d97019").unwrap(), 0xB1D9_7019);
        assert_eq!(parse_mac("B1:D9:70:19extra").unwrap(), 0xB1D9_7019);
        // 不足 4 字节 → 报错。
        assert!(parse_mac("B1D9").is_err());
        assert!(parse_mac("").is_err());
    }

    #[test]
    fn xxtea_roundtrip() {
        // 加解密互逆（加密是 C 版的逐字移植；解密仅用于本测试验证结构）。
        let key = [0xB1D9_7019u32, 0x0000_0000, 0x0000_0000, 0x0000_0000];
        let mut plain = [0u8; ENCRYPTED_PACKET_LEN];
        for index in 0..ENCRYPTED_PACKET_LEN {
            plain[index] = (index * 37 + 11) as u8;
        }
        let mut original = plain;

        xxtea_encrypt(&mut plain, &key);
        assert_ne!(plain, original, "加密应当改变内容");

        // 镜像解密：legacy 加密的最后一步用 key[3^e]（C 版循环结束后
        // a6==31 的 quirk），标准 XXTEA 解密不能直接还原；这里按加密的
        // 运算顺序逐项求逆（已用独立脚本验证互逆）。
        const DELTA: u32 = 0x9E37_79B9;
        const ROUNDS: u32 = 6;
        const N: usize = 32;
        let mut v = [0u32; N];
        for index in 0..N {
            v[index] = u32::from_le_bytes(plain[index * 4..index * 4 + 4].try_into().unwrap());
        }
        let mut sum = DELTA.wrapping_mul(ROUNDS);
        for _ in 0..ROUNDS {
            let e = ((sum >> 2) & 3) as usize;
            // 逆加密最后一步：加密用 z=v[30]、y=v[0]、k[3^e]。
            {
                let y = v[0];
                let z = v[N - 2];
                let mixed = ((z >> 5) ^ (y << 2)).wrapping_add((y >> 3) ^ (z << 4))
                    ^ ((sum ^ y).wrapping_add(key[(31 & 3) ^ e] ^ z));
                v[N - 1] = v[N - 1].wrapping_sub(mixed);
            }
            // 逆操作 30..1：操作 i 用 z=v[i-1]、y=v[i+1]、k[i&3^e]。
            for i in (1..N - 1).rev() {
                let y = v[i + 1];
                let z = v[i - 1];
                let mixed = ((z >> 5) ^ (y << 2)).wrapping_add((y >> 3) ^ (z << 4))
                    ^ ((sum ^ y).wrapping_add(key[(i & 3) ^ e] ^ z));
                v[i] = v[i].wrapping_sub(mixed);
            }
            // 逆操作 0：操作 0 用 z=v[31]（轮初值）、y=v[1]、k[e]。
            {
                let y = v[1];
                let z = v[N - 1];
                let mixed = ((z >> 5) ^ (y << 2)).wrapping_add((y >> 3) ^ (z << 4))
                    ^ ((sum ^ y).wrapping_add(key[e] ^ z));
                v[0] = v[0].wrapping_sub(mixed);
            }
            sum = sum.wrapping_sub(DELTA);
        }
        let mut decrypted = [0u8; ENCRYPTED_PACKET_LEN];
        for index in 0..N {
            decrypted[index * 4..index * 4 + 4].copy_from_slice(&v[index].to_le_bytes());
        }

        assert_eq!(decrypted, original, "镜像解密应当还原原文");
    }

    #[test]
    fn xxtea_is_key_dependent() {
        let mut buffer_a = [7u8; ENCRYPTED_PACKET_LEN];
        let mut buffer_b = [7u8; ENCRYPTED_PACKET_LEN];
        xxtea_encrypt(&mut buffer_a, &[1, 2, 3, 4]);
        xxtea_encrypt(&mut buffer_b, &[1, 2, 3, 5]);
        assert_ne!(buffer_a, buffer_b);
    }

    #[test]
    fn soft_mouse_layout() {
        let mouse = SoftMouse {
            button: 0x11,
            x: -5,
            y: 300,
            wheel: 0,
        };
        let bytes = mouse.to_bytes();
        assert_eq!(bytes.len(), 56);
        assert_eq!(&bytes[0..4], &0x11i32.to_le_bytes());
        assert_eq!(&bytes[4..8], &(-5i32).to_le_bytes());
        assert_eq!(&bytes[8..12], &300i32.to_le_bytes());
        assert_eq!(&bytes[12..16], &0i32.to_le_bytes());
        // point[10] 全零。
        assert!(bytes[16..56].iter().all(|&b| b == 0));
    }

    #[test]
    fn rng_is_seeded_and_varied() {
        let rng = Rng::seeded();
        let first = rng.next_u32();
        let second = rng.next_u32();
        assert_ne!(first, second);
    }
}
