"""Make the official fixed-size YOLOX ONNX exports accept any stride-32 input size.
Weights are untouched; only the declared shapes and the flatten Reshape targets change.
python unlock_yolox.py in.onnx out.onnx"""
import sys, onnx, numpy as np
from onnx import numpy_helper as nh
m = onnx.load(sys.argv[1]); g = m.graph
for t, dims in ((g.input[0], [1, 3, "h", "w"]), (g.output[0], [1, "n", 85])):
    for d, v in zip(t.type.tensor_type.shape.dim, dims):
        d.ClearField("dim_value"); d.ClearField("dim_param")
        if isinstance(v, str): d.dim_param = v
        else: d.dim_value = v
del g.value_info[:]
ini = {i.name: i for i in g.initializer}; const = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
for n in g.node:
    if n.op_type == "Resize": assert not (len(n.input) > 3 and n.input[3]), "Resize uses fixed sizes"
    if n.op_type != "Reshape": continue
    k = n.input[1]; src = ini.get(k); a = nh.to_array(src if src is not None else const[k].attribute[0].t); print("reshape", a)
    b = np.array([1, 85, -1], np.int64); assert a[1] == 85, a; t = nh.from_array(b, k)
    (src if src is not None else const[k].attribute[0].t).CopyFrom(t)
names = {i.name for i in g.initializer}; keep = [i for i in g.input if i.name not in names]; del g.input[:]; g.input.extend(keep)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
