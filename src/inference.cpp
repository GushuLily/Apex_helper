#include "inference.hpp"

#include <dml_provider_factory.h>
#include <onnxruntime_cxx_api.h>

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <windows.h>

#if defined(_MSC_VER)
// 推理热路径（letterbox 预处理 / 输出解码 / NMS）即使在 Debug 构建也开启编译优化：
// Debug(/Od + /RTC1) 下预处理单帧 ~5.6ms（纯标量循环开销）；本 TU 关闭运行时检查并打开 g/t 优化后
// 实测 ~2.5ms（见 _scratch/ai_timing.log）。ONNX Runtime 本身是预编译 Release 库，不受工程 Debug 配置影响。
#pragma runtime_checks("scu", off)
// 注意：用 "on" 只会回到命令行默认（Debug=/Od），必须显式打开 g/t（全局优化 + 速度优先）。
#pragma optimize("gt", on)
#endif

namespace apex {
namespace {

using Microsoft::WRL::ComPtr;

// ---------------------------------------------------------------------------
// NMS
// ---------------------------------------------------------------------------

struct BoxEdges {
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
};

BoxEdges edges_of(const Detection& d) noexcept {
    const double hw = static_cast<double>(d.w) * 0.5;
    const double hh = static_cast<double>(d.h) * 0.5;
    const double cx = static_cast<double>(d.cx);
    const double cy = static_cast<double>(d.cy);
    return BoxEdges{cx - hw, cy - hh, cx + hw, cy + hh};
}

// 用 double 计算 IoU，避免大坐标下 float 中间结果溢出/丢精度。
double iou_of(const Detection& a, const Detection& b) noexcept {
    const BoxEdges ea = edges_of(a);
    const BoxEdges eb = edges_of(b);
    const double iw = std::min(ea.x2, eb.x2) - std::max(ea.x1, eb.x1);
    const double ih = std::min(ea.y2, eb.y2) - std::max(ea.y1, eb.y1);
    if (!(iw > 0.0) || !(ih > 0.0)) return 0.0;
    const double inter = iw * ih;
    const double area_a = std::max(0.0, ea.x2 - ea.x1) * std::max(0.0, ea.y2 - ea.y1);
    const double area_b = std::max(0.0, eb.x2 - eb.x1) * std::max(0.0, eb.y2 - eb.y1);
    const double uni = area_a + area_b - inter;
    if (!(uni > 0.0)) return 0.0;
    return inter / uni;
}

// ---------------------------------------------------------------------------
// 输出布局（运行时按真实张量形状判别）
// ---------------------------------------------------------------------------

enum class OutputKind {
    ChannelsFirst,  // [1, 4 + C, N]：Apex [1,5,8400] / YOLOv8 [1,84,8400]
    EndToEnd,       // [1, N, 6]：x1, y1, x2, y2, score, class_id
};

struct OutputDesc {
    OutputKind kind = OutputKind::ChannelsFirst;
    std::int64_t classes = 0;  // 通道优先：C = dim1 - 4
    std::int64_t anchors = 0;  // 通道优先：N = dim2
    std::int64_t rows = 0;     // 端到端：N = dim1
};

std::string shape_text(const std::vector<std::int64_t>& shape) {
    std::string s = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

std::string layout_text(const OutputDesc& desc, const std::vector<std::int64_t>& shape) {
    std::string s = desc.kind == OutputKind::ChannelsFirst ? "channels-first " : "end2end ";
    s += shape_text(shape);
    if (desc.kind == OutputKind::ChannelsFirst) {
        s += " (4 box + " + std::to_string(desc.classes) + " class)";
    } else {
        s += " (x1,y1,x2,y2,score,class)";
    }
    return s;
}

// 判别具体（静态）形状：
//   - dim2 == 6 且 dim1 != 6：端到端 [1, N, 6]（NMS 后输出）；
//   - 否则 dim1 >= 5：通道优先 [1, 4 + C, N]（Apex 的 dim1 = 5，YOLOv8 的 dim1 = 84）；
//   - dim1 == dim2 == 6：按端到端处理（兜底；真正的 2 类通道优先模型不会用 N=6）。
bool classify_output(const std::vector<std::int64_t>& shape, OutputDesc& desc,
                     std::string& err) {
    if (shape.size() != 3) {
        err = "unsupported output rank: expected 3D [1, ...], got " + shape_text(shape);
        return false;
    }
    if (shape[0] != 1) {
        err = "unsupported output batch size: expected 1, got " + shape_text(shape);
        return false;
    }
    const std::int64_t d1 = shape[1];
    const std::int64_t d2 = shape[2];
    if (d1 <= 0 || d2 <= 0) {
        err = "output shape has non-positive dimensions: " + shape_text(shape);
        return false;
    }
    if (d2 == 6 && d1 != 6) {
        desc = OutputDesc{};
        desc.kind = OutputKind::EndToEnd;
        desc.rows = d1;
        return true;
    }
    if (d1 >= 5) {
        desc = OutputDesc{};
        desc.kind = OutputKind::ChannelsFirst;
        desc.classes = d1 - 4;
        desc.anchors = d2;
        return true;
    }
    if (d2 == 6) {
        desc = OutputDesc{};
        desc.kind = OutputKind::EndToEnd;
        desc.rows = d1;
        return true;
    }
    err = "unsupported YOLO output shape: " + shape_text(shape) +
          " (expected channels-first [1,4+C,N] e.g. [1,5,8400]/[1,84,8400], "
          "or end-to-end [1,N,6])";
    return false;
}

// ---------------------------------------------------------------------------
// UTF-8 -> UTF-16（ORT 在 Windows 上以 wchar_t* 接收模型路径）
// ---------------------------------------------------------------------------

bool utf8_to_wide(const std::string& s, std::wstring& out) {
    if (s.empty()) {
        out.clear();
        return true;
    }
    const int len = static_cast<int>(s.size());
    const int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), len, nullptr, 0);
    if (need <= 0) return false;
    out.assign(static_cast<std::size_t>(need), L'\0');
    const int written =
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), len, out.data(), need);
    return written == need;
}

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// ---------------------------------------------------------------------------
// 解码（纯函数，便于独立推理）
// ---------------------------------------------------------------------------

bool is_valid_box(float cx, float cy, float w, float h, float score) noexcept {
    return std::isfinite(cx) && std::isfinite(cy) && std::isfinite(w) && std::isfinite(h) &&
           std::isfinite(score) && w > 0.0f && h > 0.0f && score > 0.0f;
}

// 张量元素按行主序：通道优先时 data[ch * N + anchor]；端到端时 data[row * 6 + col]。
void decode_output(const float* data, std::size_t count, const OutputDesc& desc,
                   std::vector<Detection>& out) {
    out.clear();
    if (desc.kind == OutputKind::ChannelsFirst) {
        const std::size_t classes = static_cast<std::size_t>(desc.classes);
        const std::size_t channels = classes + 4U;
        const std::size_t anchors = static_cast<std::size_t>(desc.anchors);
        if (channels * anchors > count) return;
        out.reserve(anchors / 8U + 1U);
        const float* p_cx = data;
        const float* p_cy = data + anchors;
        const float* p_w = data + 2U * anchors;
        const float* p_h = data + 3U * anchors;
        for (std::size_t i = 0; i < anchors; ++i) {
            // 通道优先 [1, 4+C, N]：前 4 通道为框，后 C 通道为各类别分数；取最大类别分并保留其下标。
            float score = data[4U * anchors + i];
            std::size_t best_class = 0;
            for (std::size_t c = 1; c < classes; ++c) {
                const float s = data[(4U + c) * anchors + i];
                if (s > score) {
                    score = s;
                    best_class = c;
                }
            }
            const float cx = p_cx[i];
            const float cy = p_cy[i];
            const float w = p_w[i];
            const float h = p_h[i];
            if (is_valid_box(cx, cy, w, h, score)) {
                out.push_back(Detection{cx, cy, w, h, score, static_cast<int>(best_class)});
            }
        }
        return;
    }

    // 端到端 [1, N, 6]：每行 [x1, y1, x2, y2, score, class_id]。
    const std::size_t rows = static_cast<std::size_t>(desc.rows);
    if (rows * 6U > count) return;
    out.reserve(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = data + r * 6U;
        const float x1 = row[0];
        const float y1 = row[1];
        const float x2 = row[2];
        const float y2 = row[3];
        const float score = row[4];
        // 第 6 列是类别/检测 id（YOLO26 one2one TopK 输出；argmax 索引经 Mod 得到）。非有限/负值记为未知 -1。
        const float cls = row[5];
        int class_id = -1;
        if (std::isfinite(cls) && cls >= 0.0f && cls <= 100000.0f) {
            class_id = static_cast<int>(std::lround(cls));
        }
        if (!(std::isfinite(x1) && std::isfinite(y1) && std::isfinite(x2) && std::isfinite(y2))) {
            continue;
        }
        const float cx = (x1 + x2) * 0.5f;
        const float cy = (y1 + y2) * 0.5f;
        const float w = x2 - x1;
        const float h = y2 - y1;
        if (is_valid_box(cx, cy, w, h, score)) {
            out.push_back(Detection{cx, cy, w, h, score, class_id});
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// 自由函数
// ---------------------------------------------------------------------------

std::vector<Detection> nms_filter(const std::vector<Detection>& dets, float iou_threshold) {
    float threshold = iou_threshold;
    if (!(threshold >= 0.0f)) threshold = 0.0f;  // 包含 NaN
    if (threshold > 1.0f) threshold = 1.0f;

    std::vector<std::size_t> order(dets.size());
    for (std::size_t i = 0; i < dets.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&dets](std::size_t a, std::size_t b) {
        const float sa = dets[a].score;
        const float sb = dets[b].score;
        const bool a_nan = std::isnan(sa);
        const bool b_nan = std::isnan(sb);
        if (a_nan != b_nan) return b_nan;  // 非 NaN 排在 NaN 之前
        if (a_nan) return false;           // 都是 NaN：保持输入顺序
        return sa > sb;
    });

    std::vector<Detection> kept;
    kept.reserve(dets.size());
    for (const std::size_t i : order) {
        bool suppressed = false;
        for (const Detection& k : kept) {
            if (dets[i].class_id != k.class_id) continue;  // 多类别：按类别分别 NMS
            if (iou_of(dets[i], k) > static_cast<double>(threshold)) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(dets[i]);
    }
    return kept;
}

Letterbox make_letterbox(int src_w, int src_h, int model_size) noexcept {
    Letterbox lb;
    if (src_w <= 0 || src_h <= 0 || model_size <= 0) return lb;
    const float scale = std::min(static_cast<float>(model_size) / static_cast<float>(src_w),
                                 static_cast<float>(model_size) / static_cast<float>(src_h));
    if (!(scale > 0.0f) || !std::isfinite(scale)) return lb;
    const int rw = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(src_w) * static_cast<double>(scale))), 1,
        model_size);
    const int rh = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(src_h) * static_cast<double>(scale))), 1,
        model_size);
    lb.src_w = src_w;
    lb.src_h = src_h;
    lb.model_size = model_size;
    lb.resized_w = rw;
    lb.resized_h = rh;
    lb.pad_x = (model_size - rw) / 2;
    lb.pad_y = (model_size - rh) / 2;
    lb.scale = scale;
    return lb;
}

Detection model_to_source(const Detection& d, const Letterbox& lb) noexcept {
    if (!lb.valid()) return d;
    const float sx = static_cast<float>(lb.resized_w) / static_cast<float>(lb.src_w);
    const float sy = static_cast<float>(lb.resized_h) / static_cast<float>(lb.src_h);
    Detection r = d;
    r.cx = (d.cx - static_cast<float>(lb.pad_x)) / sx;
    r.cy = (d.cy - static_cast<float>(lb.pad_y)) / sy;
    r.w = d.w / sx;
    r.h = d.h / sy;
    return r;
}

Detection model_to_client(const Detection& d, const Letterbox& lb, int origin_x,
                          int origin_y) noexcept {
    Detection r = model_to_source(d, lb);
    if (lb.valid()) {
        r.cx += static_cast<float>(origin_x);
        r.cy += static_cast<float>(origin_y);
    }
    return r;
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

struct Detector::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "apex_detector"};
    Ort::MemoryInfo memory_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session;

    std::wstring model_path_w;
    std::string provider;       // "directml" | "cpu"
    std::string input_name;
    std::string output_name;
    std::string output_layout;
    std::string fallback_reason;
    std::map<int, std::string> class_names;  // ONNX metadata["names"]：类别 id -> 名称（可空）
    bool end2end = false;                    // 输出为端到端 [1,N,6]（NMS-free）

    int model_size = 0;
    int dml_device_id = 0;
    bool input_255 = false;
    bool auto_fallback = false;

    std::vector<float> input;  // NCHW [1,3,S,S]，跨帧复用

    // ---- 零拷贝 GPU 输入（仅同适配器 DML1 会话） ----
    bool gpu_session = false;                 // 会话建在自有 D3D12 设备 + DML 设备 + 命令队列上（DML1）
    ComPtr<ID3D12Device> d3d12_device;
    ComPtr<ID3D12CommandQueue> d3d12_queue;
    ComPtr<IDMLDevice> dml_device;
    const OrtDmlApi* dml_api = nullptr;
    bool gpu_bound = false;
    std::uint64_t gpu_bound_luid = 0;
    int gpu_bound_slots = 0;
    int gpu_bound_model = 0;
    std::unique_ptr<Ort::MemoryInfo> gpu_mem_info;
    std::vector<ComPtr<ID3D12Resource>> gpu_resources;
    std::vector<void*> gpu_allocs;
    std::vector<Ort::Value> gpu_inputs;

    // 双线性缩放查找表（仅依赖帧尺寸与 letterbox，尺寸变化时才重建）。
    std::vector<int> x0;
    std::vector<int> x1;
    std::vector<float> wx;
    std::vector<int> y0;
    std::vector<int> y1;
    std::vector<float> wy;
    int table_w = 0;
    int table_h = 0;
    int table_model = 0;
};

namespace {

// 解析 Ultralytics ONNX metadata["names"]："{0: '敌人', 1: '队友', 2: '倒地', 3: '装置'}"。
// 支持单/双引号与不带引号的简单名字；UTF-8 字节原样保留；非法片段跳过，绝不影响模型加载。
std::map<int, std::string> parse_class_names(const char* text) {
    std::map<int, std::string> out;
    if (text == nullptr) return out;
    const std::string s(text);
    std::size_t i = 0;
    const std::size_t n = s.size();
    auto skip_ws = [&]() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    };
    auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
    while (i < n) {
        while (i < n && !is_digit(s[i])) ++i;  // 找下一个可能的类别 id
        if (i >= n) break;
        const std::size_t num_begin = i;
        long long id = 0;
        while (i < n && is_digit(s[i])) {
            id = id * 10 + (s[i] - '0');
            if (id > 1000000) break;
            ++i;
        }
        if (id > 1000000) {
            i = num_begin + 1;
            continue;
        }
        skip_ws();
        if (i >= n || s[i] != ':') {  // 不是 "id:" 形式（例如名字里的数字）：从下一个字符继续找
            i = num_begin + 1;
            continue;
        }
        ++i;  // ':'
        skip_ws();
        if (i >= n) break;
        std::string name;
        if (s[i] == '\'' || s[i] == '"') {
            const char quote = s[i++];
            bool closed = false;
            while (i < n) {
                const char c = s[i++];
                if (c == '\\' && i < n) {
                    name.push_back(s[i++]);
                    continue;
                }
                if (c == quote) {
                    closed = true;
                    break;
                }
                name.push_back(c);
            }
            if (!closed) break;
            while (i < n && s[i] != ',' && s[i] != '}') ++i;
        } else {
            while (i < n && s[i] != ',' && s[i] != '}') name.push_back(s[i++]);
            while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.pop_back();
        }
        out[static_cast<int>(id)] = name;
        while (i < n && s[i] != ',') {
            if (s[i] == '}') {
                ++i;
                break;
            }
            ++i;
        }
        if (i < n && s[i] == ',') ++i;
    }
    return out;
}

// 释放零拷贝输入绑定（先销毁引用 DML 分配的 OrtValue，再释放分配与 D3D12 资源）。
void clear_gpu_binding(Detector::Impl& im) {
    im.gpu_inputs.clear();
    for (void* p : im.gpu_allocs) {
        if (p != nullptr && im.dml_api != nullptr) {
            OrtStatus* st = im.dml_api->FreeGPUAllocation(p);
            if (st != nullptr) Ort::GetApi().ReleaseStatus(st);
        }
    }
    im.gpu_allocs.clear();
    im.gpu_resources.clear();
    im.gpu_mem_info.reset();
    im.gpu_bound = false;
    im.gpu_bound_luid = 0;
    im.gpu_bound_slots = 0;
    im.gpu_bound_model = 0;
}

// 在与抓屏相同的适配器（LUID）上创建 D3D12 设备 + 命令队列 + DML 设备，并取 OrtDmlApi。
// 全部成功才返回 true；失败时输出 err（调用方会退回旧 DML / CPU 路径）。
bool create_same_adapter_dml(const GpuSessionHost& host, ComPtr<ID3D12Device>& dev,
                             ComPtr<ID3D12CommandQueue>& queue, ComPtr<IDMLDevice>& dml,
                             const OrtDmlApi*& api, std::string& err) {
    err.clear();
    ComPtr<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        err = "CreateDXGIFactory1 failed (0x" + std::to_string(static_cast<unsigned>(hr)) + ")";
        return false;
    }
    LUID luid{};
    luid.LowPart = static_cast<DWORD>(host.adapter_luid & 0xFFFFFFFFull);
    luid.HighPart = static_cast<LONG>(host.adapter_luid >> 32);
    ComPtr<IDXGIAdapter1> adapter;
    hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    if (FAILED(hr)) {
        err = "EnumAdapterByLuid failed (0x" + std::to_string(static_cast<unsigned>(hr)) + ")";
        return false;
    }
    hr = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) {
        err = "D3D12CreateDevice failed (0x" + std::to_string(static_cast<unsigned>(hr)) + ")";
        return false;
    }
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    // 推理是与游戏共用 GPU 的低延迟小负载：高优先级队列降低对局中命令被游戏渲染挤压的尾延迟。
    // 空载回放 FP16 run 均值 3.20→3.08ms（含下一行的 spin 合计约 -3.8%，两轮 15s 交叉）；
    // 实机 ABBA 对照 run 均值 3.79→3.49ms、p95 7.18→6.99ms。
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    hr = dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
    if (FAILED(hr)) {
        err = "CreateCommandQueue failed (0x" + std::to_string(static_cast<unsigned>(hr)) + ")";
        return false;
    }
    hr = DMLCreateDevice(dev.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&dml));
    if (FAILED(hr)) {
        err = "DMLCreateDevice failed (0x" + std::to_string(static_cast<unsigned>(hr)) + ")";
        return false;
    }
    api = nullptr;
    OrtStatus* st = Ort::GetApi().GetExecutionProviderApi(
        "DML", ORT_API_VERSION, reinterpret_cast<const void**>(&api));
    if (st != nullptr) {
        err = std::string("GetExecutionProviderApi(DML): ") + Ort::GetApi().GetErrorMessage(st);
        Ort::GetApi().ReleaseStatus(st);
        return false;
    }
    if (api == nullptr) {
        err = "GetExecutionProviderApi(DML) returned null";
        return false;
    }
    return true;
}

// 创建会话并探测模型契约。任何失败都不修改 im 中已提交的状态（事务式）。
// host 可用时用同适配器 D3D12/DML1（零拷贝前提）；否则退回 OrtSessionOptionsAppendExecutionProvider_DML。
bool build_session(Detector::Impl& im, bool use_dml, const GpuSessionHost* host, std::string& err) {
    err.clear();
    try {
        Ort::SessionOptions options;
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        // DirectML 要求禁用内存模式；CPU 路径沿用同一设置，行为一致。
        options.DisableMemPattern();
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        ComPtr<ID3D12Device> dev12;
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<IDMLDevice> dml;
        const OrtDmlApi* dml_api = nullptr;
        bool gpu_session = false;
        if (use_dml) {
            // 会话调优（实测见 _scratch/bench_opt）：DML 等 GPU 完成时让 CPU 自旋而非阻塞唤醒，
            // 降低等待唤醒延迟（与高优先级队列合计：空载 FP16 run 3.20→3.08ms，实机 3.79→3.49ms）。
            // 以下保持默认、实测不可关：
            //   - 图融合：关闭（ep.dml.disable_graph_fusion=1）后 FP16 run 从 ~3.1ms 退化到 ~9.9ms；
            //   - DML 内存 arena：关闭（ep.dml.disable_memory_arena=1）后退化到 ~7.2ms；
            //   - graph capture：要求全部节点分区到 DML，本模型 Shape/Mod 在 CPU 上，启用即会话创建失败。
            options.AddConfigEntry("ep.dml.enable_cpu_sync_spinning", "1");
            if (host != nullptr && host->available) {
                std::string gpu_err;
                if (!create_same_adapter_dml(*host, dev12, queue, dml, dml_api, gpu_err)) {
                    err = gpu_err;
                    return false;
                }
                Ort::ThrowOnError(
                    dml_api->SessionOptionsAppendExecutionProvider_DML1(options, dml.Get(), queue.Get()));
                gpu_session = true;
            } else {
                Ort::ThrowOnError(
                    OrtSessionOptionsAppendExecutionProvider_DML(options, im.dml_device_id));
            }
        }

        auto session = std::make_unique<Ort::Session>(im.env, im.model_path_w.c_str(), options);

        // 模型内嵌类别名（可选）：metadata_props["names"]，例如 26s 模型 {0:'敌人',1:'队友',2:'倒地',3:'装置'}。
        // 取不到/解析失败不影响会话创建（类别仅用于显示与按类别过滤）。
        std::map<int, std::string> class_names;
        try {
            Ort::ModelMetadata meta = session->GetModelMetadata();
            Ort::AllocatorWithDefaultOptions meta_allocator;
            Ort::AllocatedStringPtr names_alloc =
                meta.LookupCustomMetadataMapAllocated("names", meta_allocator);
            if (names_alloc && names_alloc.get() != nullptr) {
                class_names = parse_class_names(names_alloc.get());
            }
        } catch (...) {
            class_names.clear();
        }

        // 运行时探测输入/输出名（Apex.onnx 实测为 "images" / "output0"，但不硬编码）。
        Ort::AllocatorWithDefaultOptions allocator;
        Ort::AllocatedStringPtr in_name_alloc = session->GetInputNameAllocated(0, allocator);
        Ort::AllocatedStringPtr out_name_alloc = session->GetOutputNameAllocated(0, allocator);
        const char* in_name_raw = in_name_alloc.get();
        const char* out_name_raw = out_name_alloc.get();
        std::string input_name = in_name_raw != nullptr ? in_name_raw : "";
        std::string output_name = out_name_raw != nullptr ? out_name_raw : "";
        if (input_name.empty() || output_name.empty()) {
            err = "model has an empty input/output tensor name";
            return false;
        }

        // 输入契约：float32 [1 或 N, 3, S, S]，S 必须为静态正数。
        const auto in_info = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        if (in_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            err = "unsupported model input element type: expected float32";
            return false;
        }
        const std::vector<std::int64_t> in_shape = in_info.GetShape();
        if (in_shape.size() != 4 || in_shape[1] != 3 || in_shape[2] <= 0 || in_shape[3] <= 0 ||
            in_shape[2] != in_shape[3] || (in_shape[0] != 1 && in_shape[0] != -1)) {
            err = "unsupported model input shape " + shape_text(in_shape) +
                  ": expected float32 NCHW [1,3,S,S] (Apex.onnx is [1,3,640,640])";
            return false;
        }
        const int model_size = static_cast<int>(in_shape[2]);
        if (model_size > 16384) {
            err = "model input size is unreasonably large: " + std::to_string(model_size);
            return false;
        }

        // 输出契约：float32、3 维、batch 1；静态形状在 init 即校验，动态形状留到 predict。
        const auto out_info = session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
        if (out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            err = "unsupported model output element type: expected float32";
            return false;
        }
        const std::vector<std::int64_t> out_shape = out_info.GetShape();
        if (out_shape.size() != 3 || (out_shape[0] != 1 && out_shape[0] != -1)) {
            err = "unsupported model output shape " + shape_text(out_shape) +
                  ": expected float32 3D [1, ...]";
            return false;
        }
        bool all_static = true;
        for (const std::int64_t d : out_shape) {
            if (d <= 0) all_static = false;
        }
        std::string layout;
        bool static_end2end = false;
        if (all_static) {
            OutputDesc desc;
            std::string layout_err;
            if (!classify_output(out_shape, desc, layout_err)) {
                err = "unsupported model output: " + layout_err;
                return false;
            }
            layout = layout_text(desc, out_shape);
            static_end2end = desc.kind == OutputKind::EndToEnd;
        } else {
            layout = "dynamic " + shape_text(out_shape);
        }

        // 全部成功：提交。
        clear_gpu_binding(im);
        im.session = std::move(session);
        im.input_name = std::move(input_name);
        im.output_name = std::move(output_name);
        im.output_layout = std::move(layout);
        im.class_names = std::move(class_names);
        im.end2end = static_end2end;
        im.model_size = model_size;
        im.input.resize(static_cast<std::size_t>(3) * static_cast<std::size_t>(model_size) *
                        static_cast<std::size_t>(model_size));
        im.gpu_session = gpu_session;
        im.d3d12_device = std::move(dev12);
        im.d3d12_queue = std::move(queue);
        im.dml_device = std::move(dml);
        im.dml_api = dml_api;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        if (err.empty()) err = "unknown exception while creating ORT session";
        return false;
    } catch (...) {
        err = "unknown non-standard exception while creating ORT session";
        return false;
    }
}

// letterbox + BGRA -> RGB 三平面 float（NCHW），input_255 控制是否归一化。
void preprocess(Detector::Impl& im, const std::uint8_t* bgra, int width, int height,
                const Letterbox& lb) {
    const int size = im.model_size;
    const std::size_t plane = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
    const float scale = im.input_255 ? 1.0f : (1.0f / 255.0f);
    const int rw = lb.resized_w;
    const int rh = lb.resized_h;

    // 缩放查找表只依赖 (width, height, model_size)：窗口尺寸不变时跨帧复用。
    if (im.table_w != width || im.table_h != height || im.table_model != size) {
        // 双线性缩放表：目标像素中心反算到源坐标，半像素对齐，边缘 clamp。
        im.x0.resize(static_cast<std::size_t>(rw));
        im.x1.resize(static_cast<std::size_t>(rw));
        im.wx.resize(static_cast<std::size_t>(rw));
        for (int dx = 0; dx < rw; ++dx) {
            const float sx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(width) /
                                 static_cast<float>(rw) -
                             0.5f;
            const float sc = std::clamp(sx, 0.0f, static_cast<float>(width - 1));
            const int ix0 = std::clamp(static_cast<int>(std::floor(sc)), 0, width - 1);
            const int ix1 = std::min(ix0 + 1, width - 1);
            im.x0[static_cast<std::size_t>(dx)] = ix0;
            im.x1[static_cast<std::size_t>(dx)] = ix1;
            im.wx[static_cast<std::size_t>(dx)] =
                std::clamp(sc - static_cast<float>(ix0), 0.0f, 1.0f);
        }
        im.y0.resize(static_cast<std::size_t>(rh));
        im.y1.resize(static_cast<std::size_t>(rh));
        im.wy.resize(static_cast<std::size_t>(rh));
        for (int dy = 0; dy < rh; ++dy) {
            const float sy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(height) /
                                 static_cast<float>(rh) -
                             0.5f;
            const float sc = std::clamp(sy, 0.0f, static_cast<float>(height - 1));
            const int iy0 = std::clamp(static_cast<int>(std::floor(sc)), 0, height - 1);
            const int iy1 = std::min(iy0 + 1, height - 1);
            im.y0[static_cast<std::size_t>(dy)] = iy0;
            im.y1[static_cast<std::size_t>(dy)] = iy1;
            im.wy[static_cast<std::size_t>(dy)] =
                std::clamp(sc - static_cast<float>(iy0), 0.0f, 1.0f);
        }
        im.table_w = width;
        im.table_h = height;
        im.table_model = size;
    }

    // 输出缓冲跨帧复用；只需要把 letterbox 填充区写为 114*scale，缩放区域下面会逐像素覆盖。
    if (im.input.size() != 3U * plane) im.input.resize(3U * plane);
    const float pad_value = 114.0f * scale;
    const std::size_t row_len = static_cast<std::size_t>(size);
    for (std::size_t ch = 0; ch < 3U; ++ch) {
        float* base = im.input.data() + ch * plane;
        // 上/下整行填充带。
        const std::size_t top_rows = static_cast<std::size_t>(lb.pad_y);
        const std::size_t bottom_start = static_cast<std::size_t>(lb.pad_y + rh);
        if (top_rows > 0) std::fill_n(base, top_rows * row_len, pad_value);
        if (bottom_start < row_len) {
            std::fill_n(base + bottom_start * row_len,
                        (row_len - bottom_start) * row_len, pad_value);
        }
        // 中间行的左/右填充带。
        const std::size_t left_pad = static_cast<std::size_t>(lb.pad_x);
        const std::size_t right_start = static_cast<std::size_t>(lb.pad_x + rw);
        if (left_pad > 0 || right_start < row_len) {
            for (int dy = 0; dy < rh; ++dy) {
                float* row = base + static_cast<std::size_t>(lb.pad_y + dy) * row_len;
                if (left_pad > 0) std::fill_n(row, left_pad, pad_value);
                if (right_start < row_len) std::fill_n(row + right_start, row_len - right_start, pad_value);
            }
        }
    }

    float* red = im.input.data();
    float* green = red + plane;
    float* blue = green + plane;
    const std::size_t src_stride = static_cast<std::size_t>(width) * 4U;

    for (int dy = 0; dy < rh; ++dy) {
        const std::size_t r = static_cast<std::size_t>(dy);
        const int sy0 = im.y0[r];
        const int sy1 = im.y1[r];
        const float wy = im.wy[r];
        const std::uint8_t* row0 = bgra + static_cast<std::size_t>(sy0) * src_stride;
        const std::uint8_t* row1 = bgra + static_cast<std::size_t>(sy1) * src_stride;
        const std::size_t dst_row =
            static_cast<std::size_t>(lb.pad_y + dy) * static_cast<std::size_t>(size) +
            static_cast<std::size_t>(lb.pad_x);

        float* red_row = red + dst_row;
        float* green_row = green + dst_row;
        float* blue_row = blue + dst_row;
        for (int dx = 0; dx < rw; ++dx) {
            const std::size_t c = static_cast<std::size_t>(dx);
            const int sx0 = im.x0[c];
            const int sx1 = im.x1[c];
            const float wx = im.wx[c];
            const std::uint8_t* p00 = row0 + static_cast<std::size_t>(sx0) * 4U;
            const std::uint8_t* p10 = row0 + static_cast<std::size_t>(sx1) * 4U;
            const std::uint8_t* p01 = row1 + static_cast<std::size_t>(sx0) * 4U;
            const std::uint8_t* p11 = row1 + static_cast<std::size_t>(sx1) * 4U;
            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w10 = wx * (1.0f - wy);
            const float w01 = (1.0f - wx) * wy;
            const float w11 = wx * wy;

            // BGRA 源：字节 0 = B，1 = G，2 = R，3 = A（忽略）。
            const float b = static_cast<float>(p00[0]) * w00 + static_cast<float>(p10[0]) * w10 +
                            static_cast<float>(p01[0]) * w01 + static_cast<float>(p11[0]) * w11;
            const float g = static_cast<float>(p00[1]) * w00 + static_cast<float>(p10[1]) * w10 +
                            static_cast<float>(p01[1]) * w01 + static_cast<float>(p11[1]) * w11;
            const float rr = static_cast<float>(p00[2]) * w00 + static_cast<float>(p10[2]) * w10 +
                             static_cast<float>(p01[2]) * w01 + static_cast<float>(p11[2]) * w11;

            red_row[dx] = rr * scale;
            green_row[dx] = g * scale;
            blue_row[dx] = b * scale;
        }
    }
}

// Run + 解码（输入张量已就绪：CPU 上传或 DML 共享缓冲绑定）。异常向上抛出，由调用方统一处理。
// run_start 为 Run 开始时刻（CPU 路径在预处理之后，GPU 路径在进入时），用于 run_ms 计时。
void run_session_and_decode(Detector::Impl& im, Ort::Value& input_tensor,
                            std::vector<Detection>& out, PredictTimings* timings,
                            std::chrono::steady_clock::time_point run_start) {
    using StageClock = std::chrono::steady_clock;
    const char* input_names[] = {im.input_name.c_str()};
    const char* output_names[] = {im.output_name.c_str()};

    std::vector<Ort::Value> outputs = im.session->Run(Ort::RunOptions{nullptr}, input_names,
                                                      &input_tensor, 1, output_names, 1);
    const auto t_run = StageClock::now();
    if (timings) {
        timings->run_ms = std::chrono::duration<double, std::milli>(t_run - run_start).count();
    }
    if (outputs.empty() || !outputs[0].IsTensor()) {
        throw std::runtime_error("model did not return a tensor output");
    }
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("model output is not float32");
    }
    const std::vector<std::int64_t> shape = info.GetShape();
    OutputDesc desc;
    // 动态输出形状在首次 Run 后才知道布局；据此刷新 end2end 标志。
    im.end2end = false;
    std::string layout_err;
    if (!classify_output(shape, desc, layout_err)) {
        throw std::runtime_error(layout_err);
    }
    im.end2end = desc.kind == OutputKind::EndToEnd;
    const std::size_t count = info.GetElementCount();
    const float* data = count > 0 ? outputs[0].GetTensorData<float>() : nullptr;
    if (data == nullptr) {
        throw std::runtime_error("model returned an empty output tensor");
    }
    im.output_layout = layout_text(desc, shape);
    decode_output(data, count, desc, out);
    if (timings) {
        timings->decode_ms =
            std::chrono::duration<double, std::milli>(StageClock::now() - t_run).count();
    }
}

// CPU 路径：预处理 + 构造 CPU 输入张量 + Run + 解码。
void run_and_decode(Detector::Impl& im, const std::uint8_t* bgra, int width, int height,
                    std::vector<Detection>& out, PredictTimings* timings) {
    using StageClock = std::chrono::steady_clock;
    if (timings) *timings = PredictTimings{};
    const auto t_start = StageClock::now();

    const Letterbox lb = make_letterbox(width, height, im.model_size);
    if (!lb.valid()) {
        throw std::runtime_error("invalid letterbox parameters");
    }
    preprocess(im, bgra, width, height, lb);
    const auto t_preprocessed = StageClock::now();
    if (timings) {
        timings->preprocess_ms =
            std::chrono::duration<double, std::milli>(t_preprocessed - t_start).count();
    }

    const std::array<std::int64_t, 4> input_shape{1, 3, im.model_size, im.model_size};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        im.memory_info, im.input.data(), im.input.size(), input_shape.data(), input_shape.size());
    run_session_and_decode(im, input_tensor, out, timings, t_preprocessed);
}

// 零拷贝 GPU 路径：输入张量是绑定到共享缓冲的 DML OrtValue；GPU 预处理已在抓屏线程完成，
// 此处 preprocess_ms = 0，run_ms 含等待 DML 完成（模型输入读取共享缓冲）。
void run_and_decode_gpu(Detector::Impl& im, int slot, std::vector<Detection>& out,
                        PredictTimings* timings) {
    using StageClock = std::chrono::steady_clock;
    if (timings) *timings = PredictTimings{};
    if (!im.gpu_bound || slot < 0 || static_cast<std::size_t>(slot) >= im.gpu_inputs.size()) {
        throw std::runtime_error("GPU input slot is not bound");
    }
    const auto t_start = StageClock::now();
    run_session_and_decode(im, im.gpu_inputs[static_cast<std::size_t>(slot)], out, timings, t_start);
}

bool run_catching(Detector::Impl& im, const std::uint8_t* bgra, int width, int height,
                  std::vector<Detection>& out, std::string& err, PredictTimings* timings) {
    err.clear();
    try {
        run_and_decode(im, bgra, width, height, out, timings);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        if (err.empty()) err = "unknown exception during inference";
    } catch (...) {
        err = "unknown non-standard exception during inference";
    }
    out.clear();
    return false;
}

bool run_catching_gpu(Detector::Impl& im, int slot, std::vector<Detection>& out, std::string& err,
                      PredictTimings* timings) {
    err.clear();
    try {
        run_and_decode_gpu(im, slot, out, timings);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        if (err.empty()) err = "unknown exception during GPU-input inference";
    } catch (...) {
        err = "unknown non-standard exception during GPU-input inference";
    }
    out.clear();
    return false;
}

}  // namespace

Detector::Detector() = default;
Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

bool Detector::init(const std::string& model_path, const std::string& provider_pref,
                    int dml_device_id, bool input_255, std::string& err,
                    const GpuSessionHost* gpu_host) {
    err.clear();
    shutdown();

    if (model_path.empty()) {
        err = "Detector::init: empty model path";
        return false;
    }
    const std::filesystem::path fs_path(
        std::u8string(reinterpret_cast<const char8_t*>(model_path.data()), model_path.size()));
    std::error_code ec;
    if (!std::filesystem::exists(fs_path, ec) || ec) {
        err = "Detector::init: model file not found: " + model_path;
        if (ec) err += " (" + ec.message() + ")";
        return false;
    }

    std::string pref = lower_ascii(provider_pref);
    if (pref.empty()) pref = "auto";
    if (pref != "auto" && pref != "directml" && pref != "cpu") {
        err = "Detector::init: unsupported provider preference '" + provider_pref +
              "' (expected auto | directml | cpu)";
        return false;
    }

    auto impl = std::make_unique<Impl>();
    if (!utf8_to_wide(model_path, impl->model_path_w)) {
        err = "Detector::init: model path is not valid UTF-8: " + model_path;
        return false;
    }
    impl->dml_device_id = dml_device_id;
    impl->input_255 = input_255;
    impl->auto_fallback = pref == "auto";

    // 会话创建策略：
    //   - 有同适配器宿主（抓屏 DXGI 设备可用）时优先 DML1（自有 D3D12/DML 设备，零拷贝前提）；
    //     DML1 失败则退回旧的 DML(device_id) 路径（CPU 输入，不能零拷贝），仍失败再按 auto 回退 CPU；
    //   - 无宿主时直接旧 DML(device_id)（或 CPU）。
    // 零拷贝绑定由 aim 线程随后调用 bind_gpu_input() 完成；init 只保证会话/设备就绪。
    if (pref == "cpu") {
        std::string cpu_err;
        if (!build_session(*impl, /*use_dml=*/false, nullptr, cpu_err)) {
            err = "Detector::init: CPU session failed: " + cpu_err;
            return false;
        }
        impl->provider = "cpu";
        impl_ = std::move(impl);
        err.clear();
        return true;
    }

    std::string fail_reason;
    std::string note;
    bool dml_ok = false;
    const bool host_available = gpu_host != nullptr && gpu_host->available;
    if (host_available) {
        std::string gpu_err;
        if (build_session(*impl, /*use_dml=*/true, gpu_host, gpu_err)) {
            dml_ok = true;
        } else {
            std::string legacy_err;
            if (build_session(*impl, /*use_dml=*/true, nullptr, legacy_err)) {
                dml_ok = true;
                note = "DML1/同适配器设备不可用（" + gpu_err + "），已改用 DML(device_id=" +
                       std::to_string(dml_device_id) + ")，零拷贝不可用";
            } else {
                fail_reason = "DML1: " + gpu_err + "; DML(device_id): " + legacy_err;
            }
        }
    } else {
        std::string dml_err;
        if (build_session(*impl, /*use_dml=*/true, nullptr, dml_err)) {
            dml_ok = true;
        } else {
            fail_reason = "DML(device_id=" + std::to_string(dml_device_id) + "): " + dml_err;
        }
    }

    if (dml_ok) {
        impl->provider = "directml";
        if (!note.empty()) impl->fallback_reason = note;
    } else if (pref == "directml") {
        err = "Detector::init: DirectML session failed: " + fail_reason;
        return false;
    } else {
        // auto：DirectML 优先；会话创建失败（或运行期失败，见 predict）即回退 CPU。
        std::string cpu_err;
        if (!build_session(*impl, /*use_dml=*/false, nullptr, cpu_err)) {
            err = "Detector::init: DirectML failed (" + fail_reason +
                  ") and CPU fallback also failed (" + cpu_err + ")";
            return false;
        }
        impl->provider = "cpu";
        impl->fallback_reason = "DirectML init failed: " + fail_reason;
    }

    impl_ = std::move(impl);
    err.clear();
    return true;
}

bool Detector::predict(const std::uint8_t* bgra, int width, int height,
                       std::vector<Detection>& out, std::string& err,
                       PredictTimings* timings) {
    out.clear();
    err.clear();
    if (timings) *timings = PredictTimings{};
    if (!impl_ || !impl_->session) {
        err = "Detector::predict: detector is not initialized";
        return false;
    }
    if (bgra == nullptr || width <= 0 || height <= 0) {
        err = "Detector::predict: invalid frame (null buffer or non-positive dimensions)";
        return false;
    }

    std::string run_err;
    PredictTimings attempt;
    if (run_catching(*impl_, bgra, width, height, out, run_err, &attempt)) {
        if (timings) *timings = attempt;
        return true;
    }

    // 运行期回退：auto 模式下 DML 在实际执行时失败（图分区/算子不支持等），
    // 重建 CPU 会话后重试一次；之后 provider() 变为 "cpu"。
    if (impl_->provider == "directml" && impl_->auto_fallback) {
        const std::string dml_err = run_err;
        std::string cpu_err;
        if (build_session(*impl_, /*use_dml=*/false, nullptr, cpu_err)) {
            impl_->provider = "cpu";
            impl_->fallback_reason = "DirectML run failed: " + dml_err;
            PredictTimings retry;
            if (run_catching(*impl_, bgra, width, height, out, run_err, &retry)) {
                attempt.preprocess_ms += retry.preprocess_ms;
                attempt.run_ms += retry.run_ms;
                attempt.decode_ms += retry.decode_ms;
                if (timings) *timings = attempt;
                return true;
            }
            attempt.preprocess_ms += retry.preprocess_ms;
            attempt.run_ms += retry.run_ms;
            attempt.decode_ms += retry.decode_ms;
            if (timings) *timings = attempt;
            err = "Detector::predict: CPU retry after DirectML failure failed: " + run_err;
            return false;
        }
        if (timings) *timings = attempt;
        err = "Detector::predict: DirectML run failed (" + dml_err +
              ") and CPU fallback init failed (" + cpu_err + ")";
        return false;
    }

    if (timings) *timings = attempt;
    err = "Detector::predict: " + run_err;
    return false;
}

bool Detector::bind_gpu_input(const GpuInputBinding& binding, std::string& err) {
    err.clear();
    if (!impl_ || !impl_->session) {
        err = "Detector::bind_gpu_input: detector is not initialized";
        return false;
    }
    if (impl_->provider != "directml" || !impl_->gpu_session || !impl_->d3d12_device ||
        !impl_->d3d12_queue || impl_->dml_api == nullptr) {
        err = "当前会话不是同适配器 DML1 会话（或未启用 DirectML），无法绑定零拷贝输入";
        return false;
    }
    if (!binding.ready || binding.slot_count <= 0 ||
        binding.slot_count > static_cast<int>(binding.handles.size())) {
        err = "GPU 输入绑定信息无效（未就绪或槽位数非法）";
        return false;
    }
    const int S = impl_->model_size;
    const std::size_t elems = 3ull * static_cast<std::size_t>(S) * static_cast<std::size_t>(S);
    const std::size_t bytes = elems * sizeof(float);
    if (binding.model_size != S || binding.input_255 != impl_->input_255 ||
        binding.buffer_bytes != static_cast<int>(bytes)) {
        err = "GPU 输入池规格与当前模型不一致（model_size/input_255/缓冲大小）";
        return false;
    }
    LUID luid = impl_->d3d12_device->GetAdapterLuid();
    const std::uint64_t dev_luid =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(luid.HighPart)) << 32) |
        static_cast<std::uint64_t>(luid.LowPart);
    if (dev_luid != binding.adapter_luid) {
        err = "推理设备与抓屏不在同一适配器（D3D12/DML 设备 LUID 与抓屏池不一致）";
        return false;
    }

    // 先释放旧绑定：避免同一共享缓冲被两个 D3D12 资源别名同时持有；失败则回到无绑定状态
    // （调用方/引擎会关闭 GPU 输出并改用 CPU 抓屏帧）。
    clear_gpu_binding(*impl_);
    std::vector<void*> allocs;  // 失败路径需释放已创建的 DML 分配
    try {
        HRESULT hr = S_OK;
        std::vector<ComPtr<ID3D12Resource>> resources;
        resources.reserve(static_cast<std::size_t>(binding.slot_count));
        for (int i = 0; i < binding.slot_count; ++i) {
            if (binding.handles[static_cast<std::size_t>(i)] == nullptr) {
                throw std::runtime_error("共享缓冲句柄为空");
            }
            ComPtr<ID3D12Resource> res;
            hr = impl_->d3d12_device->OpenSharedHandle(
                static_cast<HANDLE>(binding.handles[static_cast<std::size_t>(i)]),
                IID_PPV_ARGS(&res));
            if (FAILED(hr)) {
                throw std::runtime_error("OpenSharedHandle 失败 (HRESULT=0x" +
                                         std::to_string(static_cast<unsigned>(hr)) + ")");
            }
            const D3D12_RESOURCE_DESC desc = res->GetDesc();
            if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
                desc.Width < static_cast<UINT64>(bytes)) {
                throw std::runtime_error("共享缓冲资源不是足够大的 buffer（截断/类型不符）");
            }
            resources.push_back(res);
        }

        // 打开后的 D3D12 资源共享资源初始为 COMMON；DML 内部把 GPU 张量视为 UAV（UNORDERED_ACCESS），
        // 在推理前切到 UNORDERED_ACCESS，之后 DML/预处理的读写都在该状态。
        {
            ComPtr<ID3D12CommandAllocator> allocator;
            hr = impl_->d3d12_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                            IID_PPV_ARGS(&allocator));
            if (FAILED(hr)) throw std::runtime_error("CreateCommandAllocator 失败");
            ComPtr<ID3D12GraphicsCommandList> list;
            hr = impl_->d3d12_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                       allocator.Get(), nullptr,
                                                       IID_PPV_ARGS(&list));
            if (FAILED(hr)) throw std::runtime_error("CreateCommandList 失败");
            std::vector<D3D12_RESOURCE_BARRIER> barriers;
            barriers.reserve(resources.size());
            for (const auto& res : resources) {
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b.Transition.pResource = res.Get();
                b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
                b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                barriers.push_back(b);
            }
            list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
            hr = list->Close();
            if (FAILED(hr)) throw std::runtime_error("CommandList::Close 失败");
            ID3D12CommandList* lists[] = {list.Get()};
            impl_->d3d12_queue->ExecuteCommandLists(1, lists);

            ComPtr<ID3D12Fence> fence;
            hr = impl_->d3d12_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
            if (FAILED(hr)) throw std::runtime_error("CreateFence 失败");
            HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (ev == nullptr) throw std::runtime_error("CreateEvent 失败");
            const HRESULT shr = impl_->d3d12_queue->Signal(fence.Get(), 1);
            if (SUCCEEDED(shr)) fence->SetEventOnCompletion(1, ev);
            const DWORD waited = SUCCEEDED(shr) ? WaitForSingleObject(ev, 5000) : WAIT_FAILED;
            CloseHandle(ev);
            if (waited != WAIT_OBJECT_0) {
                throw std::runtime_error("等待共享缓冲状态切换超时/失败");
            }
        }

        // DML 显存包装 + OrtValue（DML 内存信息；数据指针是 DML allocation 句柄，非 CPU 指针）。
        auto mem_info = std::make_unique<Ort::MemoryInfo>(
            "DML", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);
        const std::array<std::int64_t, 4> dims{1, 3, S, S};
        std::vector<Ort::Value> values;
        allocs.reserve(resources.size());
        values.reserve(resources.size());
        for (const auto& res : resources) {
            void* alloc = nullptr;
            OrtStatus* st = impl_->dml_api->CreateGPUAllocationFromD3DResource(res.Get(), &alloc);
            if (st != nullptr) {
                const std::string msg = Ort::GetApi().GetErrorMessage(st);
                Ort::GetApi().ReleaseStatus(st);
                throw std::runtime_error("CreateGPUAllocationFromD3DResource 失败: " + msg);
            }
            allocs.push_back(alloc);
            values.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, static_cast<float*>(alloc), elems, dims.data(), dims.size()));
        }

        // 提交（此时不再抛异常）。
        impl_->gpu_mem_info = std::move(mem_info);
        impl_->gpu_resources = std::move(resources);
        impl_->gpu_allocs = std::move(allocs);
        impl_->gpu_inputs = std::move(values);
        impl_->gpu_bound = true;
        impl_->gpu_bound_luid = dev_luid;
        impl_->gpu_bound_slots = binding.slot_count;
        impl_->gpu_bound_model = S;
        return true;
    } catch (const std::exception& e) {
        for (void* p : allocs) {
            if (p != nullptr && impl_->dml_api != nullptr) {
                OrtStatus* st = impl_->dml_api->FreeGPUAllocation(p);
                if (st != nullptr) Ort::GetApi().ReleaseStatus(st);
            }
        }
        err = std::string("绑定零拷贝 GPU 输入失败: ") + e.what();
        return false;
    } catch (...) {
        for (void* p : allocs) {
            if (p != nullptr && impl_->dml_api != nullptr) {
                OrtStatus* st = impl_->dml_api->FreeGPUAllocation(p);
                if (st != nullptr) Ort::GetApi().ReleaseStatus(st);
            }
        }
        err = "绑定零拷贝 GPU 输入失败: 未知异常";
        return false;
    }
}

void Detector::unbind_gpu_input() noexcept {
    if (impl_) clear_gpu_binding(*impl_);
}

bool Detector::gpu_input_ready() const noexcept {
    return impl_ && impl_->gpu_session && impl_->gpu_bound && !impl_->gpu_inputs.empty();
}

bool Detector::gpu_capable() const noexcept {
    return impl_ && impl_->provider == "directml" && impl_->gpu_session &&
           impl_->d3d12_device != nullptr;
}

bool Detector::predict_gpu(int slot, std::vector<Detection>& out, std::string& err,
                           PredictTimings* timings) {
    out.clear();
    err.clear();
    if (timings) *timings = PredictTimings{};
    if (!impl_ || !impl_->session) {
        err = "Detector::predict_gpu: detector is not initialized";
        return false;
    }
    if (!impl_->gpu_session || !impl_->gpu_bound || slot < 0 ||
        static_cast<std::size_t>(slot) >= impl_->gpu_inputs.size()) {
        err = "Detector::predict_gpu: GPU 输入槽位未绑定";
        return false;
    }

    std::string run_err;
    PredictTimings attempt;
    if (run_catching_gpu(*impl_, slot, out, run_err, &attempt)) {
        if (timings) *timings = attempt;
        return true;
    }

    // 运行期回退：auto 模式下 DML 执行失败时重建 CPU 会话；当前帧没有 CPU 像素可重试，
    // 返回失败并由引擎关闭 GPU 输出，下一帧改用 CPU 抓屏帧（predict()）。
    if (impl_->provider == "directml" && impl_->auto_fallback) {
        const std::string dml_err = run_err;
        std::string cpu_err;
        if (build_session(*impl_, /*use_dml=*/false, nullptr, cpu_err)) {
            impl_->provider = "cpu";
            impl_->fallback_reason = "DirectML GPU-input run failed: " + dml_err;
            if (timings) *timings = attempt;
            err = "DirectML GPU 输入运行失败，已切换 CPU 会话；下一帧改用 CPU 抓屏帧: " + dml_err;
            return false;
        }
        if (timings) *timings = attempt;
        err = "DirectML GPU 输入运行失败 (" + dml_err + ")，且 CPU 回退初始化失败 (" + cpu_err + ")";
        return false;
    }
    if (timings) *timings = attempt;
    err = "Detector::predict_gpu: " + run_err;
    return false;
}

void Detector::shutdown() { impl_.reset(); }

bool Detector::ready() const noexcept { return impl_ != nullptr && impl_->session != nullptr; }

int Detector::model_size() const noexcept { return impl_ ? impl_->model_size : 0; }

const std::string& Detector::provider() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->provider : empty;
}

const std::string& Detector::input_name() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->input_name : empty;
}

const std::string& Detector::output_name() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->output_name : empty;
}

const std::string& Detector::output_layout() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->output_layout : empty;
}

const std::string& Detector::fallback_reason() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->fallback_reason : empty;
}

std::map<int, std::string> Detector::class_names() const {
    return impl_ ? impl_->class_names : std::map<int, std::string>{};
}

bool Detector::output_is_end2end() const noexcept { return impl_ && impl_->end2end; }

std::string Detector::class_name(int class_id) const {
    if (!impl_) return {};
    const auto it = impl_->class_names.find(class_id);
    return it == impl_->class_names.end() ? std::string() : it->second;
}

}  // namespace apex
