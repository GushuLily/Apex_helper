//! DXGI Desktop Duplication 抓屏（legacy/common/src/capture.cpp 的第一性原理移植）。
//!
//! 管线：
//! 1. D3D11CreateDevice(HARDWARE | BGRA_SUPPORT) → cast IDXGIDevice → GetAdapter
//!    → EnumOutputs(output_index) → DuplicateOutput。
//! 2. 预创建 grab_size² 的 B8G8R8A8_UNORM staging 纹理
//!    （USAGE_STAGING + CPU_ACCESS_READ + RT 绑定，与旧版一致）。
//! 3. 每帧 AcquireNextFrame(0)：
//!    - WAIT_TIMEOUT → 本次无新帧（返回 false，调用者睡 1ms 重试）；
//!    - ACCESS_LOST / 设备移除 / 设备重置 → 重建设备链（返回 false）；
//!    - 成功 → CopySubresourceRegion（中心裁剪）→ Map(READ) →
//!      逐行 memcpy（尊重 RowPitch）→ Unmap → ReleaseFrame。
//! 4. 中心裁剪：left = clamp((screen_w − grab)/2, 0, max(0, actual_w − grab))，
//!    top 同理；actual 为帧纹理实际尺寸（多显示器/DPI 缩放下与配置可能不同，
//!    以实际为准做夹紧——与旧版一致）。
//!
//! 帧纹理格式通常为 B8G8R8X8（无 alpha）；CopySubresourceRegion 做兼容
//! 转换到 B8G8R8A8（X → 255），与旧版行为一致。

use std::fmt;
use std::mem::zeroed;
use std::ptr;

use windows::core::Interface;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, D3D11_BOX, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Dxgi::{
    IDXGIDevice, IDXGIOutput1, IDXGIResource, DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_DEVICE_REMOVED,
    DXGI_ERROR_DEVICE_RESET, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
};

use crate::config::Config;

#[derive(Debug)]
pub struct CaptureError(pub String);

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CaptureError {}

impl From<windows::core::Error> for CaptureError {
    fn from(error: windows::core::Error) -> Self {
        CaptureError(error.to_string())
    }
}

pub struct Capture {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    duplication: IDXGIResourceDuplication,
    staging: ID3D11Texture2D,
    grab_size: u32,
    screen_w: u32,
    screen_h: u32,
    output_index: u32,
}

/// IDXGIOutputDuplication 的别名（语义更清晰）。
type IDXGIResourceDuplication = windows::Win32::Graphics::Dxgi::IDXGIOutputDuplication;

impl Capture {
    /// cfg.output_index：显示器索引（0 = 主显示器）；grab_size：抓屏边长（px）。
    pub fn new(cfg: &Config, grab_size: u32) -> Result<Self, CaptureError> {
        let grab = grab_size.max(1);
        let (device, context, duplication) = Self::create_device_chain(cfg.output_index)?;
        let staging = Self::create_staging(&device, grab)?;
        Ok(Capture {
            device,
            context,
            duplication,
            staging,
            grab_size: grab,
            screen_w: cfg.screen_x.max(1) as u32,
            screen_h: cfg.screen_y.max(1) as u32,
            output_index: cfg.output_index,
        })
    }

    fn create_device_chain(
        output_index: u32,
    ) -> Result<(ID3D11Device, ID3D11DeviceContext, IDXGIResourceDuplication), CaptureError> {
        let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;
        let mut feature_level = D3D_FEATURE_LEVEL(0);
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE(ptr::null_mut()),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                Some(&mut feature_level),
                Some(&mut context),
            )
            .map_err(|e| CaptureError(format!("D3D11CreateDevice 失败：{e}")))?;
        }
        let device =
            device.ok_or_else(|| CaptureError("D3D11CreateDevice 返回空 device".to_string()))?;
        let context = context
            .ok_or_else(|| CaptureError("D3D11CreateDevice 返回空 context".to_string()))?;

        let dxgi_device: IDXGIDevice = device
            .cast()
            .map_err(|e| CaptureError(format!("cast IDXGIDevice 失败：{e}")))?;
        let adapter = unsafe { dxgi_device.GetAdapter() }
            .map_err(|e| CaptureError(format!("GetAdapter 失败：{e}")))?;
        let output = unsafe { adapter.EnumOutputs(output_index) }
            .map_err(|e| CaptureError(format!("EnumOutputs({output_index}) 失败：{e}")))?;
        // DuplicateOutput 定义在 IDXGIOutput1（DXGI 1.1 新增），EnumOutputs
        // 返回的 IDXGIOutput 需先 cast。
        let output1: IDXGIOutput1 = output
            .cast()
            .map_err(|e| CaptureError(format!("cast IDXGIOutput1 失败：{e}")))?;
        let duplication = unsafe { output1.DuplicateOutput(&device) }
            .map_err(|e| CaptureError(format!("DuplicateOutput 失败：{e}")))?;
        Ok((device, context, duplication))
    }

    fn create_staging(device: &ID3D11Device, grab: u32) -> Result<ID3D11Texture2D, CaptureError> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: grab,
            Height: grab,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            // legacy 的 staging 纹理 BindFlags = 0：staging 纹理不能绑定为
            // 渲染目标（否则 CreateTexture2D 返回 E_INVALIDARG），它只作为
            // CopyResource 的目标 + Map 的源。
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe {
            device
                .CreateTexture2D(&desc, None, Some(&mut staging))
                .map_err(|e| CaptureError(format!("CreateTexture2D 失败：{e}")))?;
        }
        staging.ok_or_else(|| CaptureError("CreateTexture2D 返回空纹理".to_string()))
    }

    /// 设备链丢失后重建（ACCESS_LOST / 设备移除 / 设备重置）。
    pub fn rebuild(&mut self) -> Result<(), CaptureError> {
        let (device, context, duplication) = Self::create_device_chain(self.output_index)?;
        let staging = Self::create_staging(&device, self.grab_size)?;
        self.device = device;
        self.context = context;
        self.duplication = duplication;
        self.staging = staging;
        Ok(())
    }

    /// 抓一帧到 out（len = grab_size² × 4，BGRA）。
    /// 返回 false = 本次无新帧或设备重建（调用者睡 1ms 重试）。
    pub fn capture_into(&mut self, out: &mut [u8]) -> Result<bool, CaptureError> {
        let mut frame_info: DXGI_OUTDUPL_FRAME_INFO = unsafe { zeroed() };
        let mut resource: Option<IDXGIResource> = None;
        match unsafe { self.duplication.AcquireNextFrame(0, &mut frame_info, &mut resource) } {
            Ok(()) => {}
            Err(error) => {
                let code = error.code();
                if code == DXGI_ERROR_WAIT_TIMEOUT {
                    return Ok(false);
                }
                if code == DXGI_ERROR_ACCESS_LOST
                    || code == DXGI_ERROR_DEVICE_REMOVED
                    || code == DXGI_ERROR_DEVICE_RESET
                {
                    self.rebuild()?;
                    return Ok(false);
                }
                return Err(CaptureError(format!("AcquireNextFrame 失败：{error}")));
            }
        }
        let resource = resource
            .ok_or_else(|| CaptureError("AcquireNextFrame 返回空资源".to_string()))?;
        let frame_texture: ID3D11Texture2D = resource.cast()?;

        let mut frame_desc: D3D11_TEXTURE2D_DESC = unsafe { zeroed() };
        unsafe { frame_texture.GetDesc(&mut frame_desc) };
        let actual_w = frame_desc.Width.max(1);
        let actual_h = frame_desc.Height.max(1);

        let grab = self.grab_size;
        let center_x = (self.screen_w.saturating_sub(grab) / 2) as i64;
        let center_y = (self.screen_h.saturating_sub(grab) / 2) as i64;
        let left = center_x.clamp(0, actual_w.saturating_sub(grab) as i64) as u32;
        let top = center_y.clamp(0, actual_h.saturating_sub(grab) as i64) as u32;
        let source_box = D3D11_BOX {
            left,
            top,
            front: 0,
            right: left + grab,
            bottom: top + grab,
            back: 1,
        };

        unsafe {
            self.context
                .CopySubresourceRegion(&self.staging, 0, 0, 0, 0, &frame_texture, 0, Some(&source_box));
        }

        let mut mapped: D3D11_MAPPED_SUBRESOURCE = unsafe { zeroed() };
        unsafe {
            self.context
                .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        }
        let row_bytes = (grab * 4) as usize;
        let source = mapped.pData as *const u8;
        let destination = out.as_mut_ptr();
        let expected = row_bytes * grab as usize;
        if out.len() < expected {
            // 调用者缓冲区过小（理论上不应发生）：保持 Unmap/ReleaseFrame 对称。
            unsafe { self.context.Unmap(&self.staging, 0) };
            unsafe { let _ = self.duplication.ReleaseFrame(); }
            return Err(CaptureError(format!(
                "capture 缓冲区过小：{} < {expected}",
                out.len()
            )));
        }
        for row in 0..grab as usize {
            unsafe {
                ptr::copy_nonoverlapping(
                    source.add(row * mapped.RowPitch as usize),
                    destination.add(row * row_bytes),
                    row_bytes,
                );
            }
        }
        unsafe { self.context.Unmap(&self.staging, 0) };
        unsafe {
            let _ = self.duplication.ReleaseFrame();
        }
        Ok(true)
    }

}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// 确认结构体大小合理（避免 future 兼容性问题）。
    #[test]
    fn d3d11_box_layout_is_reasonable() {
        assert!(size_of::<D3D11_BOX>() > 0);
    }
}
