#pragma once
// 推理模块：ONNX Runtime 会话（DirectML 优先 / CPU 回退）+ 运行时模型契约探测
//           + letterbox 预处理 + YOLO 输出解码 + NMS。
//
// 根目录 Apex.onnx 实测契约（protobuf 元数据与 ORT 运行时探测一致）：
//   input  "images"  float32 [1, 3, 640, 640]   NCHW，RGB，归一化在模型外部完成
//   output "output0" float32 [1, 5, 8400]       通道优先 [1, 4 + C, N]，此处 C = 1
//   每个 anchor 一列 [cx, cy, w, h, score]（模型输入像素空间，score 已含激活）。
// 因此本模块不硬编码 640 / "images" / "output0"，而是运行时探测名称与形状，
// 并支持以下两类 YOLO 输出布局（float32、3 维、batch = 1）：
//   A. 通道优先 [1, 4 + C, N]（C >= 1）：Apex [1, 5, 8400]、YOLOv8 [1, 84, 8400]；
//      前 4 通道为 cx, cy, w, h，其余 C 个通道为各类别置信度，score = max(类别分数)。
//   B. 端到端 [1, N, 6]（N != 6，或 N == 6 时的兜底）：NMS 后的
//      [x1, y1, x2, y2, score, class_id]（模型输入像素空间；第 6 列保留为 Detection::class_id）。
//      26s 模型（YOLO26 one2one TopK，nms=False）实测为 [1,300,6]；类别名来自 ONNX metadata["names"]。
// 两类布局均保留 class_id：通道优先取各类别分数 argmax 下标，端到端取第 6 列（非法/非有限为 -1）。
// 两类布局的 Detection 坐标统一为模型输入像素坐标（0..model_size 的 letterbox 画布），
// 用 make_letterbox()/model_to_source() 可逆变换回原始帧坐标。
//
// predict() 不做置信度阈值过滤与 NMS：返回所有 score > 0 且宽高为正的有限候选框
// （通道优先按 anchor 顺序、端到端按行顺序）。调用方按 conf_threshold 过滤，
// 再用 nms_for_output(dets, end2end, 0.45)：通道优先按类别 NMS(0.45)；
// 26s 端到端 one2one 输出实测在低阈值下仍会给出同目标重复框（IoU 0.71–0.98），
// 因此使用更严格的“重复框清理”阈值 0.65，仅抑制近重复框，避免整类被二次 NMS 误删。
#include "types.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace apex {

// 标准 NMS（cx,cy,w,h 表示）：按 score 从高到低贪心保留（同分保持入参顺序），
// 与任一已保留的同类别框的 IoU 严格大于 iou_threshold 的框被抑制。
// 多类别模型按 class_id 分别做 NMS（不同类别的重叠框互不抑制，避免队友框压掉敌人框）。
// 不修改入参。
// iou_threshold 先夹到 [0,1]（非有限值按 0 处理）。返回按 score 降序的保留框。
std::vector<Detection> nms_filter(const std::vector<Detection>& dets, float iou_threshold);

// letterbox 变换参数：原图等比缩放到 (resized_w, resized_h) 后居中贴到
// model_size x model_size 画布，四周填充灰度 114；缩放使用向下取整的整数像素边距。
struct Letterbox {
    int src_w = 0;
    int src_h = 0;
    int model_size = 0;
    int resized_w = 0;
    int resized_h = 0;
    int pad_x = 0;
    int pad_y = 0;
    // 名义等比缩放 min(model_size/src_w, model_size/src_h)；因 resized 尺寸取整，
    // 精确映射按每轴比例 resized_w/src_w、resized_h/src_h（见 model_to_source）。
    float scale = 0.0f;

    bool valid() const noexcept {
        return scale > 0.0f && model_size > 0 && resized_w > 0 && resized_h > 0 &&
               src_w > 0 && src_h > 0;
    }
};

// 由原始帧尺寸与模型输入边长计算 letterbox；任意参数非正时返回 scale = 0 的无效结果。
Letterbox make_letterbox(int src_w, int src_h, int model_size) noexcept;

// 把模型输入像素空间的检测框映射回原始帧像素空间：
//   x_src = (x_model - pad_x) * src_w / resized_w，y 轴同理（宽高按对应轴比例缩放）。
// lb 无效时原样返回。
Detection model_to_source(const Detection& d, const Letterbox& lb) noexcept;

// 模型输入像素 -> Apex 客户区屏幕坐标：先按 letterbox 反算到抓取区域像素，再加区域原点偏移。
// 准星区域检测下，模型只看到客户区中心区域；这个两步换算保证 2048×1152 / 2560×1440 等
// 不同客户区、不同检测区域尺寸（随 FOV 变化）都能落到正确的屏幕位置。
Detection model_to_client(const Detection& d, const Letterbox& lb, int origin_x, int origin_y) noexcept;

// 端到端重复框清理阈值：26s [1,300,6] 的 one2one TopK 输出实测重复框 IoU 0.71–0.98（conf=0.15）；
// 0.65 可清除同目标近重复框，同时保留 IoU<0.65 的独立重叠目标（如两名贴近的敌人）。
inline constexpr float kEnd2EndDuplicateIou = 0.65f;

// 按输出布局选择去重策略：
//   end2end=true （26s [1,N,6]）：仅做轻量同类重复框清理（IoU >= 0.65；实测 0.15 阈值下存在重复框）；
//   end2end=false（640 [1,5,8400]）：常规按类别 NMS（IoU > iou_threshold，固定 0.45）。
inline std::vector<Detection> nms_for_output(const std::vector<Detection>& conf_filtered,
                                            bool end2end, float iou_threshold) {
    return nms_filter(conf_filtered, end2end ? kEnd2EndDuplicateIou : iou_threshold);
}

// 单次 predict 的分段耗时（steady_clock，毫秒；未执行到的阶段保持 0）。
// auto 模式运行期回退 CPU 时，两段尝试的耗时累加在一起。
struct PredictTimings {
    double preprocess_ms = 0.0;  // letterbox + BGRA->RGB float NCHW + 归一化
    double run_ms = 0.0;         // Ort::Session::Run（+ 构造输入张量 / 取输出张量）
    double decode_ms = 0.0;      // 输出张量解码（全部候选框，不含阈值过滤/NMS）
};

// 零拷贝 GPU 会话宿主：抓屏 DXGI 设备所在适配器的 LUID。提供时 Detector 在同一适配器上创建
// D3D12 设备 + DML 设备 + 命令队列，并用 OrtDmlApi::SessionOptionsAppendExecutionProvider_DML1
// 让 ORT 直接使用它们——这样抓屏线程 D3D11 compute 写出的共享缓冲（同进程共享句柄）可在
// 同一 GPU 上被 DML 直接绑定为模型输入，无需 staging Map / CPU memcpy / 上传。
struct GpuSessionHost {
    bool available = false;
    std::uint64_t adapter_luid = 0;
};

// 零拷贝 GPU 输入绑定信息（来自抓屏线程的共享缓冲池）。
//   handles[i] 为 D3D11 共享结构化缓冲句柄（D3D12 OpenSharedHandle 使用，同适配器/同进程）。
//   buffer_bytes 必须等于 3 * model_size² * sizeof(float)；slot_count <= 8。
struct GpuInputBinding {
    bool ready = false;
    std::uint64_t adapter_luid = 0;
    std::uint64_t generation = 0;
    int model_size = 0;
    bool input_255 = false;
    int slot_count = 0;
    int buffer_bytes = 0;
    std::array<void*, 8> handles{};
};

// 检测器。创建后需先 init()；析构自动 shutdown()。
// 线程模型：同一实例不允许并发调用 init/predict/shutdown。
class Detector {
public:
    struct Impl;  // 内部实现（PIMPL，定义在 inference.cpp；调用方无需关心）

    Detector();
    ~Detector();
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;

    // 加载模型并创建会话（重复调用会先 shutdown）。
    //   model_path     : UTF-8 模型路径（绝对路径，或相对进程当前目录）
    //   provider_pref  : "auto"（DirectML 优先，任何失败回退 CPU）| "directml"（仅 DirectML）
    //                    | "cpu"（仅 CPU）；大小写不敏感，其他值报错
    //   dml_device_id  : DirectML 适配器序号（传给 ORT，0 = 默认）
    //   input_255      : true = 网络输入保留 0..255；false = 除以 255 归一化到 [0,1]
    //   gpu_host       : 非空且 available 时，在同一适配器上建 D3D12+DML 设备并用 DML1 创建会话
    //                    （零拷贝绑定前提）；该路径失败会退回旧的 DML(device_id) 路径，再失败才回退 CPU。
    // 成功返回 true 且 err 清空；失败返回 false、err 为原因，对象回到未初始化状态。
    bool init(const std::string& model_path, const std::string& provider_pref,
              int dml_device_id, bool input_255, std::string& err,
              const GpuSessionHost* gpu_host = nullptr);

    // 对一帧 BGRA（行主序紧密排列，每像素 4 字节，A 被忽略）做 letterbox + 归一化 +
    // 推理 + 解码，结果写入 out（模型输入像素坐标，未做置信度过滤/NMS，见文件头）。
    // bgra/width/height 非法或推理失败返回 false 并写 err，out 被清空。
    // timings 非空时写出本次各阶段耗时（失败时也写出已执行阶段）。
    bool predict(const std::uint8_t* bgra, int width, int height,
                 std::vector<Detection>& out, std::string& err,
                 PredictTimings* timings = nullptr);

    // ---- 零拷贝 GPU 输入（仅 DML1/同适配器会话可用；由 aim 线程在 Run 之后 release 抓屏槽位） ----
    // 绑定共享缓冲：D3D12 OpenSharedHandle → 转为 UNORDERED_ACCESS → DML 分配包装 → OrtValue。
    // 重新绑定会替换旧绑定；失败时保留旧绑定不变（除非发生了设备/会话重建）。err 说明原因。
    bool bind_gpu_input(const GpuInputBinding& binding, std::string& err);
    // 释放 GPU 输入绑定（不销毁会话）。
    void unbind_gpu_input() noexcept;
    // 绑定是否就绪（slot_count>0 且会话仍是 DML1）。
    bool gpu_input_ready() const noexcept;
    // 当前会话是否具备零拷贝绑定能力（DML1/自有 D3D12 设备）。
    bool gpu_capable() const noexcept;
    // 零拷贝输入推理：slot 为绑定时的槽位索引；preprocess_ms 恒为 0（GPU 预处理在抓屏线程，
    // 计入抓屏分段 gpu_preprocess / cap_acquire）。
    bool predict_gpu(int slot, std::vector<Detection>& out, std::string& err,
                     PredictTimings* timings = nullptr);

    // 释放会话与缓冲；可重复调用。
    void shutdown();

    bool ready() const noexcept;
    // 模型输入边长（方形，运行时从输入张量形状探测）；未初始化返回 0。
    int model_size() const noexcept;
    // 实际生效的执行提供者："directml" 或 "cpu"；未初始化返回空串。
    const std::string& provider() const noexcept;
    // 运行时探测到的输入/输出张量名；未初始化返回空串。
    const std::string& input_name() const noexcept;
    const std::string& output_name() const noexcept;
    // 运行时探测到的输出布局描述（含实际形状，例如 "channels-first [1,5,8400]"）。
    const std::string& output_layout() const noexcept;
    // "auto" 模式下回退到 CPU 的原因（init 或首次 predict 失败时记录）；未回退为空串。
    const std::string& fallback_reason() const noexcept;
    // 当前输出是否为端到端（YOLO26 one2one / NMS-free）格式 [1,N,6]。
    // end2end 输出已由模型内部完成 TopK/NMS，调用方不应再叠加 NMS（会误抑制重叠目标）。
    bool output_is_end2end() const noexcept;
    // 运行时从 ONNX metadata_props["names"] 解析出的类别表（例如 {0:"敌人",1:"队友",2:"倒地",3:"装置"}）；
    // 模型未内嵌 names 时为空。键即 Detection::class_id。
    std::map<int, std::string> class_names() const;
    // 类别 id -> 名称；未收录返回空串。
    std::string class_name(int class_id) const;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace apex
