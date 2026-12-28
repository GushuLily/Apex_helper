# convert_fp16.py - 将默认 FP32 模型 apex_v26m_416.onnx 转为 FP16（IO 保持 FP32）。
#
# 用法（在仓库根目录执行）：
#   python scripts/convert_fp16.py                 # 生成 apex_v26m_416_fp16.onnx
#   python scripts/convert_fp16.py --src a.onnx --dst b.onnx
#
# 依赖：onnx + onnxruntime（使用 onnxruntime.transformers.float16.convert_float_to_float16）。
# 开发机上可用已有环境：C:\Users\rebro\miniconda3\envs\quant\python.exe。
#
# 关键点（实测于 ORT 1.24.4 + DirectML 1.15.4，RTX 4060）：
#   1) keep_io_types=True：输入/输出仍为 float32，与 C++ 侧零拷贝 float32 共享缓冲、float32 解码兼容，
#      模型内部权重与计算为 FP16（仅多出 input/output Cast）。模型体积 81.58MB -> 40.87MB。
#   2) 必须把 TopK 也转为 FP16：ORT 转换器默认 op_block_list 会保留 TopK 为 FP32；这种混合精度 TopK
#      会让 DirectML 的图融合在 CompileGraph 阶段失败（DmlGraphFusionHelper.cpp(588) E_INVALIDARG），
#      会话无法创建。TopK 也转 FP16 后融合开启、会话正常。Resize 的 scales 输入仍由转换器保持 FP32。
#   3) ORT 1.29 的转换器把 keep_io_types 的 Cast 追加到图尾，需做稳定拓扑排序后 ONNX checker 才通过。
#   4) 转换后检出一致性（同帧对比）：30 帧离线真实画面 30/30 匹配；实机 430 帧同帧 recall 99.77%
#      （唯一差异是 0.35 阈值边界上 score 差 0.046 的一个框）、类别 0 差异、IoU>=0.994。
import argparse
import hashlib
import os

import onnx
from onnx import TensorProto
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16


def topo_sort(model):
    """稳定拓扑排序：修复转换器把输入/输出 Cast 追加到图尾导致的非拓扑序。"""
    import heapq

    g = model.graph
    nodes = list(g.node)
    producer = {}
    for idx, n in enumerate(nodes):
        for out in n.output:
            if out:
                producer[out] = idx
    consumers = {i: set() for i in range(len(nodes))}
    indeg = [0] * len(nodes)
    for idx, n in enumerate(nodes):
        deps = {producer[i] for i in n.input if i in producer and producer[i] != idx}
        indeg[idx] = len(deps)
        for p in deps:
            consumers[p].add(idx)
    ready = [i for i in range(len(nodes)) if indeg[i] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for c in consumers[i]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(ready, c)
    if len(order) != len(nodes):
        raise RuntimeError(f"graph has a cycle: sorted {len(order)}/{len(nodes)}")
    old = list(g.node)
    del g.node[:]
    for i in order:
        g.node.append(old[i])
    return model


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=os.path.join(root, "apex_v26m_416.onnx"))
    ap.add_argument("--dst", default=os.path.join(root, "apex_v26m_416_fp16.onnx"))
    args = ap.parse_args()

    print(f"loading {args.src} ({os.path.getsize(args.src)} bytes, sha256={sha256(args.src)})")
    m32 = onnx.load(args.src)
    # 默认屏蔽表去掉 TopK：TopK 也必须 FP16，否则 DML 图融合 CompileGraph 失败（见文件头说明）。
    block_ops = [op for op in DEFAULT_OP_BLOCK_LIST if op != "TopK"]
    m16 = convert_float_to_float16(m32, keep_io_types=True, op_block_list=block_ops)
    m16 = topo_sort(m16)
    onnx.checker.check_model(m16)
    onnx.save(m16, args.dst)

    g = m16.graph
    fp16_init = sum(1 for i in g.initializer if i.data_type == TensorProto.FLOAT16)
    fp32_init = sum(1 for i in g.initializer if i.data_type == TensorProto.FLOAT)
    casts = sum(1 for n in g.node if n.op_type == "Cast")
    io = [(v.name, v.type.tensor_type.elem_type) for v in list(g.input) + list(g.output)]
    print(f"saved {args.dst} ({os.path.getsize(args.dst)} bytes, sha256={sha256(args.dst)})")
    print(f"nodes={len(g.node)} casts={casts} initializers: fp16={fp16_init} fp32={fp32_init} io(elem_type)={io}")
    # 期望：IO elem_type=1 (FLOAT32)；权重全 FP16；有少量新增 Cast。metadata（类别名/end2end 等）原样保留。
    assert all(t == TensorProto.FLOAT for _, t in io), "IO 必须保持 float32"
    assert fp16_init == len(g.initializer), "应全部权重为 FP16（TopK 已不再留 FP32）"


if __name__ == "__main__":
    main()
