"""Splits OneOCR's line networks for the graphics card: engine/models/lines/<nnn>_cnn.onnx and <nnn>_tail.onnx.

    python make_line_models.py

The CNN reads a strip: many lines side by side, `px` uint8 [strips, 60, width, 3], with black gaps between them. In
the original every line is read alone, with zeros outside its edges in every convolution. Here the masks m1..m4 (one per
resolution, 1 inside a line) put those zeros back before each 3x3 convolution, so a line's features are the same numbers
whatever stands next to it. Its output `feat<s>` has one column per s pixels. The tail (the recurrent layers and the
output layer, or the classifier's small layers) is the rest of the original graph, untouched; it runs on the processor.

The CJK recognizer has 32632 classes, and its output layer costs the processor more than everything before it. That
layer is integer arithmetic (uint8 x int8, sums far below 2^24), exact in float32, so for this network it is the layer
that goes to the card: <nnn>_front (picture -> the layer's uint8 input) stays on the processor, exactly the original, and
<nnn>_head runs on the card (uint8 -> the classes above `floor`, a log-probability: `id` = column x classes + class,
ascending, and `v`). A column has one or two such classes as a rule and up to 800 where the print is poor.
"""
import os, sys
import onnx
from onnx import TensorProto as TP, helper as h, numpy_helper as nh
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, r"..\engine\models\ocr\resources")
OUT = os.path.join(HERE, r"..\engine\models\lines")
# the classifier and the Latin recognizer; the other scripts stay on the processor
NETS = ["001_checkpoint.007.onnx", "008_checkpoint.005_quant.onnx"]
CJK = "003_checkpoint.005_quant.onnx"  # Japanese, Chinese, Korean
FEAT = "convfeat"


def attr(n, name):
    return next(list(a.ints) for a in n.attribute if a.name == name)


def split(name):
    m = onnx.load(os.path.join(SRC, name))
    g, cnn, tail, level, masks = m.graph, [], [], {"data": 0}, set()
    done = False
    for n in g.node:
        if done:
            tail.append(n)
            continue
        assert n.op_type in ("Conv", "Relu", "MaxPool"), n.op_type
        n = onnx.NodeProto.FromString(n.SerializeToString())
        x, lv = n.input[0], level[n.input[0]]
        if n.op_type == "MaxPool":
            assert attr(n, "strides") == attr(n, "kernel_shape")
            lv += attr(n, "strides")[1] == 2
        elif n.op_type == "Conv" and attr(n, "kernel_shape") == [3, 3] and x != "data":
            assert attr(n, "strides") == [1, 1] and attr(n, "pads")[1] == 1
            cnn.append(h.make_node("Mul", [x, f"m{lv}"], [x + "_in"]))
            masks.add(lv)
            n.input[0] = x + "_in"
        cnn.append(n)
        level[n.output[0]] = lv
        done = n.output[0] == FEAT
    feat = f"feat{1 << level[FEAT]}"
    cnn[-1].output[0] = feat
    init = {i.name: i for i in g.initializer}
    use = lambda ns: [init[i] for i in dict.fromkeys(x for n in ns for x in n.input) if i in init]
    head = [h.make_node("Cast", ["px"], ["px_f"], to=TP.FLOAT), h.make_node("Transpose", ["px_f"], ["px_t"], perm=[0, 3, 1, 2]),
            h.make_node("Mul", ["px_t", "inv"], ["data"])]
    inv = nh.from_array(np.float32(1.0 / 255.0), "inv")
    ins = [h.make_tensor_value_info("px", TP.UINT8, ["n", 60, "w", 3])]
    ins += [h.make_tensor_value_info(f"m{lv}", TP.FLOAT, ["n", 1, 1, f"w{lv}"]) for lv in sorted(masks)]
    a = h.make_model(h.make_graph(head + cnn, "cnn", ins, [h.make_tensor_value_info(feat, TP.FLOAT, ["n", None, None, None])], use(cnn) + [inv]),
                     opset_imports=[h.make_opsetid("", 13)], ir_version=7)
    onnx.checker.check_model(a)
    b = onnx.ModelProto()
    b.CopyFrom(m)
    del b.graph.node[:], b.graph.initializer[:], b.graph.input[:]
    b.graph.node.extend(tail)
    b.graph.initializer.extend(use(tail))
    b.graph.input.extend([h.make_tensor_value_info(FEAT, TP.FLOAT, [1, None, None, "t"])])
    os.makedirs(OUT, exist_ok=True)
    for part, x in (("cnn", a), ("tail", b)):
        p = os.path.join(OUT, f"{name[:3]}_{part}.onnx")
        if os.path.exists(p):
            os.remove(p)
        onnx.save(x, p)
        print(os.path.basename(p), f"{os.path.getsize(p) / 1e6:.1f} MB", feat, "masks", sorted(masks))



def rest(m, nodes, ins, out, path):
    """nodes of m from `ins` to `out`, as a model"""
    init = {i.name: i for i in m.graph.initializer}
    g = h.make_graph(nodes, "part", ins, [out], [init[i] for i in dict.fromkeys(x for n in nodes for x in n.input) if i in init])
    x = h.make_model(g, opset_imports=m.opset_import, ir_version=m.ir_version)
    if os.path.exists(path):
        os.remove(path)
    onnx.save(x, path)
    print(os.path.basename(path), f"{os.path.getsize(path) / 1e6:.1f} MB")


def split_head(name):
    m = onnx.load(os.path.join(SRC, name))
    v = {i.name: nh.to_array(i) for i in m.graph.initializer}
    ns = list(m.graph.node)
    k = next(i for i, n in enumerate(ns) if n.op_type == "MatMulIntegerToFloat")
    q, w, qs, ws, qz, wz, b = ns[k].input
    assert ns[k + 1].op_type == "LogSoftmax" and len(ns) == k + 2 and ns[k - 1].output[0] == q
    out = h.make_tensor_value_info(q, TP.UINT8, ["t", 1, v[w].shape[0]])
    pre = os.path.join(OUT, name[:3])
    rest(m, ns[:k], [i for i in m.graph.input if i.name == "data"], out, pre + "_front.onnx")
    W = v[w].astype(np.float32) - v[wz].astype(np.float32)
    assert np.abs(W).sum(0).max() * 255 < 2 ** 24
    con = {"W": W, "zp": np.float32(v[qz]), "s": (v[qs] * v[ws]).astype(np.float32), "b": v[b], "flat": np.array([-1], np.int64)}
    g = h.make_graph([h.make_node("Cast", ["q"], ["qf"], to=TP.FLOAT), h.make_node("Sub", ["qf", "zp"], ["x"]), h.make_node("MatMul", ["x", "W"], ["i"]),
                      h.make_node("Mul", ["i", "s"], ["y"]), h.make_node("Add", ["y", "b"], ["z"]), h.make_node("LogSoftmax", ["z"], ["l"], axis=1),
                      h.make_node("Reshape", ["l", "flat"], ["lf"]), h.make_node("Greater", ["lf", "floor"], ["c"]), h.make_node("NonZero", ["c"], ["nz"]),
                      h.make_node("Reshape", ["nz", "flat"], ["id"]), h.make_node("Gather", ["lf", "id"], ["v"])], "head",
                     [h.make_tensor_value_info("q", TP.UINT8, ["n", W.shape[0]]), h.make_tensor_value_info("floor", TP.FLOAT, [1])],
                     [h.make_tensor_value_info("v", TP.FLOAT, ["c"]), h.make_tensor_value_info("id", TP.INT64, ["c"])],
                     [nh.from_array(np.asarray(x), n) for n, x in con.items()])
    x = h.make_model(g, opset_imports=[h.make_opsetid("", 13)], ir_version=7)
    onnx.checker.check_model(x)
    onnx.save(x, pre + "_head.onnx")
    print(name[:3] + "_head.onnx", f"{os.path.getsize(pre + '_head.onnx') / 1e6:.1f} MB")


for f in NETS:
    split(f)
split_head(CJK)
