//! ONNX 推理（旧版 inference.cpp 的第一性原理移植）。
//!
//! 会话选项与旧版一致：SEQUENTIAL 执行 + DisableMemPattern + 全部图优化。
//! EP 选择（EXECUTION_PROVIDER）：
//! - `directml`：DML EP（DML_DEVICE_ID 选设备）；构建不含 DML 时报错；
//! - `cpu`：不注册任何 EP——ORT 默认即 CPU（与旧版一致）；
//! - `auto`：DML 可用则用，否则警告并回退 CPU（旧版在 DML EP 构造失败时回退）。
//!
//! model_size：经 OrtApi 原始接口（`ort::api()` + `AsPointer`）读取输入形状
//! [1,3,N,N]。校验与旧版一致：4 维、通道数 = 3、方形、N > 0（旧版不查第 0 维）。
//!
//! 预处理：BGRA → RGB 平面 NCHW f32（与旧版一致）：
//! - 源与目标同尺寸 → 逐平面直接拷贝（平面 c 取源通道 2−c）；
//! - 否则双线性采样：s = (d+0.5)·z − 0.5，夹紧 + 分数插值（与旧版一致）；
//! - INPUT_255 = true → 不除以 255（模型期望 0..255 输入）。
//!
//! 后处理：输出 [1,5,N]（非转置）或 [1,N,5]（转置）→ (cx,cy,w,h,conf)。
//! conf ≤ CONF_T 丢弃；class_id = TARGET（单类模型，与旧版一致）；
//! NMS：按分数降序，IoU > IOU_T（严格大于）抑制（与旧版一致）。

use std::ffi::CStr;
use std::fmt;
use std::path::Path;
use std::time::Instant;

use ort::ep::DirectML;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use ort::environment::Environment;
use ort::session::Session;
use ort::AsPointer;

use crate::aim::Detection;
use crate::config::Config;

/// 推理层错误。消息面向终端用户（中文）。
#[derive(Debug)]
pub struct InferenceError(pub String);

impl fmt::Display for InferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for InferenceError {}

impl From<ort::Error> for InferenceError {
    fn from(error: ort::Error) -> Self {
        InferenceError(error.to_string())
    }
}

impl From<ort::Error<ort::session::builder::SessionBuilder>> for InferenceError {
    fn from(error: ort::Error<ort::session::builder::SessionBuilder>) -> Self {
        InferenceError(error.to_string())
    }
}

pub struct Model {
    session: Session,
    /// 模型输入边长 N（输入形状 [1,3,N,N]）。
    pub model_size: u32,
    /// 实际使用的执行提供程序（状态行显示）："DirectML" / "CPU"。
    pub provider_name: &'static str,
    output_name: String,
    input_255: bool,
    conf_t: f64,
    iou_t: f64,
    target: i32,
    /// 最近一次 infer 的耗时（毫秒），供状态行显示。
    pub last_preprocess_ms: f64,
    pub last_run_ms: f64,
    pub last_postprocess_ms: f64,
}

impl Model {
    /// 打开模型并创建会话。`model_path` 必须已解析为绝对路径。
    pub fn load(
        env: &Environment,
        cfg: &Config,
        model_path: &Path,
    ) -> Result<Model, InferenceError> {
        let mut builder = Session::builder(env)?
            .with_parallel_execution(false)?
            .with_memory_pattern(false)?
            .with_optimization_level(GraphOptimizationLevel::All)?;

        let provider = cfg.execution_provider.trim().to_ascii_lowercase();
        let provider_name = match provider.as_str() {
            "cpu" => "CPU",
            "directml" => {
                if ort::ep::directml::api().is_none() {
                    return Err(InferenceError(
                        "此构建不包含 DirectML EP（EXECUTION_PROVIDER=directml）；\
                         请确认 ort 的 directml feature 已启用"
                            .to_string(),
                    ));
                }
                builder = builder.with_execution_providers([dml(cfg.dml_device_id)])?;
                "DirectML"
            }
            "auto" => {
                if ort::ep::directml::api().is_some() {
                    builder = builder.with_execution_providers([dml(cfg.dml_device_id)])?;
                    "DirectML"
                } else {
                    eprintln!("warning: DirectML EP 不可用，回退 CPU（EXECUTION_PROVIDER=auto）");
                    "CPU"
                }
            }
            other => {
                return Err(InferenceError(format!(
                    "EXECUTION_PROVIDER 必须为 auto/directml/cpu，得到 {other:?}"
                )))
            }
        };

        let session = builder.commit_from_file(model_path)?;

        let inputs = session.inputs();
        let outputs = session.outputs();
        let input_name = inputs
            .first()
            .map(|outlet| outlet.name().to_string())
            .unwrap_or_default();
        let output_name = outputs
            .first()
            .map(|outlet| outlet.name().to_string())
            .unwrap_or_default();
        if input_name.is_empty() || output_name.is_empty() {
            return Err(InferenceError("模型缺少输入或输出名称".to_string()));
        }

        let model_size = detect_input_size(&session)?;

        Ok(Model {
            session,
            model_size,
            provider_name,
            output_name,
            input_255: cfg.input_255,
            conf_t: cfg.conf_t,
            iou_t: cfg.iou_t,
            target: cfg.target,
            last_preprocess_ms: 0.0,
            last_run_ms: 0.0,
            last_postprocess_ms: 0.0,
        })
    }

    /// 一次推理：`frame`（BGRA，source_size × source_size）→ 检测框（模型坐标系）。
    ///
    /// `input_buf` 跨帧复用（旧版也持有固定输入缓冲区）。本方法要求 `&mut self`：
    /// ort 2.0 的 `Session::run` 独占借用会话。
    pub fn infer(
        &mut self,
        frame: &[u8],
        source_size: u32,
        input_buf: &mut Vec<f32>,
    ) -> Result<Vec<Detection>, InferenceError> {
        let n = self.model_size as usize;

        let t0 = Instant::now();
        preprocess(frame, source_size, n, self.input_255, input_buf);
        let t1 = Instant::now();

        let shape = [1i64, 3, n as i64, n as i64];
        let tensor = TensorRef::from_array_view((shape, input_buf.as_slice()))?;
        let outputs = self.session.run(ort::inputs![tensor])?;

        let t2 = Instant::now();
        let output = outputs
            .get(&self.output_name)
            .ok_or_else(|| {
                InferenceError(format!("模型输出 {} 不存在", self.output_name))
            })?;
        let (dims, data) = output.try_extract_tensor::<f32>()?;
        let dims: &[i64] = dims;
        let detections = postprocess(dims, data, self.conf_t, self.iou_t, self.target)?;

        self.last_preprocess_ms = t1.duration_since(t0).as_secs_f64() * 1000.0;
        self.last_run_ms = t2.duration_since(t1).as_secs_f64() * 1000.0;
        self.last_postprocess_ms = Instant::now().duration_since(t2).as_secs_f64() * 1000.0;
        Ok(detections)
    }
}

fn dml(device_id: u32) -> ort::ep::ExecutionProviderDispatch {
    DirectML::default().with_device_id(device_id as i32).build()
}

/// 经 OrtApi 原始接口读取模型输入形状。校验与旧版一致：
/// 4 维、[1] == 3、[2] == [3] > 0（旧版不检查第 0 维）。
fn detect_input_size(session: &Session) -> Result<u32, InferenceError> {
    let api = ort::api();
    let session_ptr: *const ort::sys::OrtSession = session.ptr();

    let mut type_info: *mut ort::sys::OrtTypeInfo = std::ptr::null_mut();
    check_status(
        unsafe { (api.SessionGetInputTypeInfo)(session_ptr, 0, &mut type_info) },
        api,
        "读取模型输入类型",
    )?;

    let mut tensor_info: *const ort::sys::OrtTensorTypeAndShapeInfo = std::ptr::null_mut();
    check_status(
        unsafe { (api.CastTypeInfoToTensorInfo)(type_info, &mut tensor_info) },
        api,
        "将模型输入类型转换为张量类型",
    )?;

    let mut element_type =
        ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    check_status(
        unsafe { (api.GetTensorElementType)(tensor_info, &mut element_type) },
        api,
        "读取模型输入元素类型",
    )?;
    if element_type != ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
    {
        unsafe { (api.ReleaseTypeInfo)(type_info) };
        return Err(InferenceError(format!(
            "模型输入元素类型必须为 float32，得到 {element_type:?}"
        )));
    }

    let mut dim_count: usize = 0;
    check_status(
        unsafe { (api.GetDimensionsCount)(tensor_info, &mut dim_count) },
        api,
        "读取模型输入维数",
    )?;
    if dim_count != 4 {
        unsafe { (api.ReleaseTypeInfo)(type_info) };
        return Err(InferenceError(format!(
            "模型输入必须为 4 维 [1,3,N,N]，得到 {dim_count} 维"
        )));
    }

    let mut dims = [0i64; 4];
    check_status(
        unsafe { (api.GetDimensions)(tensor_info, dims.as_mut_ptr(), 4) },
        api,
        "读取模型输入维度",
    )?;
    unsafe { (api.ReleaseTypeInfo)(type_info) };

    if dims[1] != 3 {
        return Err(InferenceError(format!(
            "模型输入通道数必须为 3，得到 {}",
            dims[1]
        )));
    }
    if dims[2] <= 0 || dims[3] <= 0 || dims[2] != dims[3] {
        return Err(InferenceError(format!(
            "模型输入必须为方形 [1,3,N,N]，得到 [1,3,{},{}]",
            dims[2], dims[3]
        )));
    }
    Ok(dims[2] as u32)
}

fn check_status(
    status: ort::sys::OrtStatusPtr,
    api: &ort::sys::OrtApi,
    context: &str,
) -> Result<(), InferenceError> {
    if status.0.is_null() {
        return Ok(());
    }
    let message = unsafe {
        let message_ptr = (api.GetErrorMessage)(status.0);
        if message_ptr.is_null() {
            format!("{context}失败")
        } else {
            format!("{context}: {}", CStr::from_ptr(message_ptr).to_string_lossy())
        }
    };
    unsafe { (api.ReleaseStatus)(status.0) };
    Err(InferenceError(message))
}

/// BGRA → RGB 平面 NCHW f32（旧版 preprocess 的第一性原理移植）。
///
/// `source_size` 与 `dest` 相同 → 逐平面直接拷贝；否则双线性采样。
/// 平面 0（R）取源通道 2，平面 1（G）取 1，平面 2（B）取 0（BGRA → RGB）。
fn preprocess(frame: &[u8], source_size: u32, dest: usize, input_255: bool, out: &mut Vec<f32>) {
    let plane = dest * dest;
    if out.len() != plane * 3 {
        out.resize(plane * 3, 0.0);
    }
    let scale = if input_255 { 1.0f32 } else { 1.0f32 / 255.0 };
    let src = source_size as usize;

    if src == dest {
        for (offset, pixel) in frame.chunks_exact(4).enumerate() {
            out[offset] = pixel[2] as f32 * scale;
            out[plane + offset] = pixel[1] as f32 * scale;
            out[plane * 2 + offset] = pixel[0] as f32 * scale;
        }
        return;
    }

    let z = src as f64 / dest as f64;
    for dy in 0..dest {
        let sy = (dy as f64 + 0.5) * z - 0.5;
        let y0 = sy.floor().clamp(0.0, (src - 1) as f64) as usize;
        let y1 = (y0 + 1).min(src - 1);
        let wy = (sy - sy.floor()).clamp(0.0, 1.0) as f32;
        for dx in 0..dest {
            let sx = (dx as f64 + 0.5) * z - 0.5;
            let x0 = sx.floor().clamp(0.0, (src - 1) as f64) as usize;
            let x1 = (x0 + 1).min(src - 1);
            let wx = (sx - sx.floor()).clamp(0.0, 1.0) as f32;

            let offset = dy * dest + dx;
            for channel in 0..3 {
                let source_channel = 2 - channel;
                let s00 = frame[(y0 * src + x0) * 4 + source_channel] as f32;
                let s01 = frame[(y0 * src + x1) * 4 + source_channel] as f32;
                let s10 = frame[(y1 * src + x0) * 4 + source_channel] as f32;
                let s11 = frame[(y1 * src + x1) * 4 + source_channel] as f32;
                let top = s00 + (s01 - s00) * wx;
                let bottom = s10 + (s11 - s10) * wx;
                let value = top + (bottom - top) * wy;
                out[channel * plane + offset] = value * scale;
            }
        }
    }
}

/// 后处理：输出张量 [1,5,N]（非转置）或 [1,N,5]（转置）→ 检测框列表。
///
/// 与旧版一致：conf ≤ conf_t 丢弃（严格）；class_id 一律为 target；
/// NMS 按分数降序、IoU > iou_t（严格大于）抑制。
fn postprocess(
    dims: &[i64],
    data: &[f32],
    conf_t: f64,
    iou_t: f64,
    target: i32,
) -> Result<Vec<Detection>, InferenceError> {
    if dims.len() != 3 {
        return Err(InferenceError(format!(
            "模型输出必须为 3 维 [1,5,N] 或 [1,N,5]，得到 {dims:?}"
        )));
    }
    let second = dims[1];
    let third = dims[2];
    let (boxes, attrs, transposed) = if second == 5 {
        (third as usize, 5usize, false)
    } else if third == 5 {
        (second as usize, 5usize, true)
    } else {
        return Err(InferenceError(format!(
            "模型输出属性数必须为 5，得到 [{},{second},{third}]",
            dims[0]
        )));
    };
    if data.len() < boxes * attrs {
        return Err(InferenceError(format!(
            "模型输出数据不足：需要 {} 个 float，得到 {}",
            boxes * attrs,
            data.len()
        )));
    }

    let at = |index: usize, attr: usize| -> f32 {
        if transposed {
            data[attr * boxes + index]
        } else {
            data[index * attrs + attr]
        }
    };

    let mut detections = Vec::new();
    for index in 0..boxes {
        let conf = at(index, 4);
        if (conf as f64) <= conf_t {
            continue;
        }
        let center_x = at(index, 0) as f64;
        let center_y = at(index, 1) as f64;
        let width = at(index, 2) as f64;
        let height = at(index, 3) as f64;
        detections.push(Detection {
            x1: center_x - width / 2.0,
            y1: center_y - height / 2.0,
            x2: center_x + width / 2.0,
            y2: center_y + height / 2.0,
            score: conf,
            class_id: target,
        });
    }
    Ok(nms(detections, iou_t))
}

/// 标准 IoU（旧版 overlap_iou）：交集 / 并集；并集 ≤ 0 时为 0。
fn overlap_iou(a: &Detection, b: &Detection) -> f64 {
    let left = a.x1.max(b.x1);
    let top = a.y1.max(b.y1);
    let right = a.x2.min(b.x2);
    let bottom = a.y2.min(b.y2);
    let inter = (right - left).max(0.0) * (bottom - top).max(0.0);
    let area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    let area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    let uni = area_a + area_b - inter;
    if uni > 0.0 {
        inter / uni
    } else {
        0.0
    }
}

/// NMS（旧版一致）：按分数降序（std::sort，不稳定），逐个保留与已保留框
/// IoU 均 ≤ iou_t 的框。
fn nms(mut boxes: Vec<Detection>, iou_threshold: f64) -> Vec<Detection> {
    boxes.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<Detection> = Vec::with_capacity(boxes.len());
    for candidate in &boxes {
        let suppressed = kept
            .iter()
            .any(|keep| overlap_iou(candidate, keep) > iou_threshold);
        if !suppressed {
            kept.push(*candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x1: f64, y1: f64, x2: f64, y2: f64, score: f32) -> Detection {
        Detection {
            x1,
            y1,
            x2,
            y2,
            score,
            class_id: 0,
        }
    }

    #[test]
    fn postprocess_non_transposed_layout() {
        // [1,5,2]：box0 conf=0.9 保留；box1 conf=0.1 ≤ CONF_T=0.2 丢弃。
        let data = [
            100.0, 100.0, 40.0, 60.0, 0.9,
            200.0, 200.0, 20.0, 20.0, 0.1,
        ];
        let dims = [1i64, 5, 2];
        let detections = postprocess(&dims, &data, 0.2, 0.48, 7).unwrap();
        assert_eq!(detections.len(), 1);
        let d = &detections[0];
        assert_eq!(d.x1, 80.0);
        assert_eq!(d.y1, 70.0);
        assert_eq!(d.x2, 120.0);
        assert_eq!(d.y2, 130.0);
        assert_eq!(d.score, 0.9);
        assert_eq!(d.class_id, 7); // 单类模型：class_id = TARGET。
    }

    #[test]
    fn postprocess_transposed_layout() {
        // [1,2,5]：属性主序。
        let data = [
            100.0, 200.0, // cx
            100.0, 200.0, // cy
            40.0, 20.0,   // w
            60.0, 20.0,   // h
            0.9, 0.1,     // conf
        ];
        let dims = [1i64, 2, 5];
        let detections = postprocess(&dims, &data, 0.2, 0.48, 0).unwrap();
        assert_eq!(detections.len(), 1);
        // box0 = (cx=100, cy=100, w=40, h=60)：x1=80, y1=70, x2=120, y2=130。
        assert_eq!(detections[0].x1, 80.0);
        assert_eq!(detections[0].y1, 70.0);
        assert_eq!(detections[0].x2, 120.0);
        assert_eq!(detections[0].y2, 130.0);
        assert_eq!(detections[0].class_id, 0);
    }

    #[test]
    fn postprocess_rejects_bad_dims_and_short_data() {
        let data = [0.0f32; 5];
        // [1,3,5]：转置布局 boxes=3，需要 15 个 float，数据不足。
        assert!(postprocess(&[1, 3, 5], &data, 0.2, 0.48, 0).is_err());
        // [1,3,4]：既非 [1,5,N] 也非 [1,N,5]。
        assert!(postprocess(&[1, 3, 4], &data, 0.2, 0.48, 0).is_err());
        // 2 维。
        assert!(postprocess(&[1, 5], &data, 0.2, 0.48, 0).is_err());
    }

    #[test]
    fn nms_suppresses_overlapping_boxes() {
        let boxes = vec![
            det(0.0, 0.0, 100.0, 100.0, 0.9),
            det(10.0, 10.0, 110.0, 110.0, 0.8),   // IoU ≈ 0.70 > 0.48 → 抑制。
            det(300.0, 300.0, 400.0, 400.0, 0.7), // 远处 → 保留。
        ];
        let kept = nms(boxes, 0.48);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].score, 0.9);
        assert_eq!(kept[1].score, 0.7);
    }

    #[test]
    fn preprocess_same_size_passthrough() {
        // 1×1 BGRA = (10, 20, 30, 255) → R=30 G=20 B=10。
        let frame = [10u8, 20, 30, 255];
        let mut out = Vec::new();
        preprocess(&frame, 1, 1, false, &mut out);
        assert_eq!(out.len(), 3);
        assert!((out[0] - 30.0 / 255.0).abs() < 1e-6);
        assert!((out[1] - 20.0 / 255.0).abs() < 1e-6);
        assert!((out[2] - 10.0 / 255.0).abs() < 1e-6);

        let mut out255 = Vec::new();
        preprocess(&frame, 1, 1, true, &mut out255);
        assert_eq!(out255[0], 30.0);
        assert_eq!(out255[1], 20.0);
        assert_eq!(out255[2], 10.0);
    }

    #[test]
    fn preprocess_bilinear_uniform_region() {
        // 2×2 全红 (0,0,255)，放大到 4×4：所有采样点都是红色 → R 平面全 1.0。
        let mut frame = vec![0u8; 2 * 2 * 4];
        for pixel in frame.chunks_exact_mut(4) {
            pixel[2] = 255;
            pixel[3] = 255;
        }
        let mut out = Vec::new();
        preprocess(&frame, 2, 4, false, &mut out);
        assert_eq!(out.len(), 4 * 4 * 3);
        for value in &out[0..16] {
            assert!((value - 1.0).abs() < 1e-6); // R 平面。
        }
        for value in &out[16..32] {
            assert!(value.abs() < 1e-6); // G 平面。
        }
        for value in &out[32..48] {
            assert!(value.abs() < 1e-6); // B 平面。
        }
    }

    #[test]
    fn overlap_iou_basics() {
        let a = det(0.0, 0.0, 10.0, 10.0, 0.9);
        let b = det(0.0, 0.0, 10.0, 10.0, 0.8);
        assert!((overlap_iou(&a, &b) - 1.0).abs() < 1e-12);
        let c = det(20.0, 0.0, 30.0, 10.0, 0.7);
        assert_eq!(overlap_iou(&a, &c), 0.0);
        // 半重叠：交 5×10=50，并 100+100−50=150 → 1/3。
        let d = det(5.0, 0.0, 15.0, 10.0, 0.6);
        assert!((overlap_iou(&a, &d) - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn infer_end_to_end_with_real_model() {
        // 推理热路径的端到端覆盖：真实模型 → preprocess → session.run →
        // 输出提取 → postprocess。模型文件缺失时跳过（干净检出 / CI）。
        let model_path = std::path::Path::new("legacy/lib/Apex.onnx");
        if !model_path.exists() {
            eprintln!("skipped: {} 不存在", model_path.display());
            return;
        }
        let env = ort::init().build().unwrap_or_else(|e| panic!("ort init: {e}"));
        let mut cfg = Config::default();
        // 用 CPU 确定性地验证 FFI 热路径；DirectML 路径由运行时测试覆盖。
        cfg.execution_provider = "cpu".into();
        let mut model =
            Model::load(&env, &cfg, model_path).unwrap_or_else(|e| panic!("model load: {e}"));
        assert!(model.model_size > 0);
        assert_eq!(model.provider_name, "CPU");

        let size = model.model_size;
        let frame = vec![128u8; size as usize * size as usize * 4];
        let mut input_buf = Vec::new();
        let detections = model
            .infer(&frame, size, &mut input_buf)
            .unwrap_or_else(|e| panic!("infer: {e}"));
        for detection in &detections {
            assert!(detection.score > 0.0);
            assert!(detection.x2 >= detection.x1);
            assert!(detection.y2 >= detection.y1);
        }
        assert!(model.last_run_ms >= 0.0);
    }
}
