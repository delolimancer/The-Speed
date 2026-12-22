"""OneOCR detector for the GPU: the INT8 graph (QLinearConv / QLinearAdd / QLinearSigmoid, which CUDA has no kernels
for) rewritten as float32 ops that carry the same integer values, with the same rounding and clamping after every
layer. Tensors hold q - zero_point as floats, so the result is the INT8 result (not a dequantized approximation).

    python detector_gpu.py <000_*.onnx> <out.onnx>
"""
import sys
import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
init = {i.name: nh.to_array(i) for i in g.initializer}
nodes, inits = [], []
zp = {}      # quantized tensor -> zero point


def const(name, a, t=np.float32):
    inits.append(nh.from_array(np.asarray(a, t), name))
    return name


def requant(x, z, out):
    """round (half to even, as MLAS) and clamp to the uint8 range, in q - zp form"""
    nodes.append(h.make_node("Round", [x], [out + "_r"]))
    nodes.append(h.make_node("Clip", [out + "_r", const(out + "_lo", np.float32(-z)), const(out + "_hi", np.float32(255 - z))], [out]))
    zp[out] = z


for n in g.node:
    o = n.output[0] if n.output else ""
    if n.op_type == "QuantizeLinear":
        s, z = float(init[n.input[1]]), int(init[n.input[2]])
        nodes.append(h.make_node("Div", [n.input[0], const(o + "_s", np.float32(s))], [o + "_d"]))
        requant(o + "_d", z, o)
    elif n.op_type == "QLinearConv":
        x, sx, zx, w, sw, zw, sy, zy, b = n.input
        assert not np.any(init[zw]) and zp[x] == int(init[zx])
        # the accumulator is an integer: rounding it removes the convolution's float error (Winograd), then the
        # requantization multiplies by MLAS's float32 scale, so every value rounds the way the CPU kernel rounds it
        k = np.float32(np.float32(init[sx]) * init[sw].astype(np.float32)) / np.float32(init[sy])
        W = const(o + "_w", init[w])
        B = const(o + "_b", init[b])
        c = h.make_node("Conv", [x, W, B], [o + "_i"])
        c.attribute.extend(list(n.attribute))
        nodes.append(c)
        nodes.append(h.make_node("Round", [o + "_i"], [o + "_ir"]))
        nodes.append(h.make_node("Mul", [o + "_ir", const(o + "_k", k.reshape(1, -1, 1, 1))], [o + "_c"]))
        requant(o + "_c", int(init[zy]), o)
    elif n.op_type == "QLinearAdd":
        a, sa, za, b, sb, zb, sc, zc = n.input
        assert zp[a] == int(init[za]) and zp[b] == int(init[zb])
        nodes.append(h.make_node("Mul", [a, const(o + "_ka", np.float32(init[sa]) / np.float32(init[sc]))], [o + "_a"]))
        nodes.append(h.make_node("Mul", [b, const(o + "_kb", np.float32(init[sb]) / np.float32(init[sc]))], [o + "_b2"]))
        nodes.append(h.make_node("Add", [o + "_a", o + "_b2"], [o + "_s"]))
        requant(o + "_s", int(init[zc]), o)
    elif n.op_type == "QLinearSigmoid":
        x, sx, zx, sy, zy = n.input
        assert zp[x] == int(init[zx])
        nodes.append(h.make_node("Mul", [x, const(o + "_kx", init[sx])], [o + "_x"]))
        nodes.append(h.make_node("Sigmoid", [o + "_x"], [o + "_sg"]))
        nodes.append(h.make_node("Div", [o + "_sg", const(o + "_sy", init[sy])], [o + "_d"]))
        requant(o + "_d", int(init[zy]), o)
    elif n.op_type == "DequantizeLinear":
        x, s, z = n.input
        assert zp[x] == int(init[z])
        nodes.append(h.make_node("Mul", [x, const(o + "_s", init[s])], [o]))
    elif n.op_type in ("Resize", "MaxPool"):
        nodes.append(n)
        zp[o] = zp[n.input[0]]
        for i in n.input[1:]:
            if i in init: inits.append(nh.from_array(init[i], i))
    elif n.op_type == "If":  # feature_p2: only made when featuremap_cond is set, the engine never sets it
        continue
    else:
        nodes.append(n)
        for i in n.input:
            if i in init: inits.append(nh.from_array(init[i], i))
seen, uniq = set(), []
for i in inits:
    if i.name not in seen: seen.add(i.name); uniq.append(i)
outs = [o for o in g.output if o.name != "feature_p2"]
ins = [i for i in g.input if i.name == "data"]
mm = h.make_model(h.make_graph(nodes, "oneocr_detector_gpu", ins, outs, initializer=uniq), opset_imports=[h.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(mm)
onnx.save(mm, dst)
print(len(nodes), "nodes,", len(outs), "outputs")
