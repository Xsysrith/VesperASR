"""Write encoder_taps_gpu.onnx next to the shipped encoder: the same network, rewritten so that every node can run on a GPU with the whole call recorded as one CUDA graph.

  python make_gpu_encoder.py MODELS_DIR

The shipped encoder does its int8 matrix products with MatMulInteger and DynamicQuantizeLinear, which onnxruntime runs on the CPU even when the GPU provider is
loaded (every one of them costs a copy across the bus), and its attention mask uses a boolean Tile that has no GPU kernel. This rewrites:
  DynamicQuantizeLinear(x)        -> the same arithmetic spelled in plain ops (min / max / scale / round / clip, ties to even)
  MatMulInteger(a, b, za, zb)     -> MatMul(float(a) - float(za), float(b) - float(zb)): the same integers, accumulated in fp32 (exact up to 2^24)
  Tile(mask, [1, 63, 1])          -> Expand to (1, 63, 63)
The result is specialised to one chunk: batch 1, 65 mel frames (a 560 ms chunk with 9 frames of left context), which is what the stream sends every 560 ms.
It holds only the graph: its weights are the shipped encoder's own .data file (nothing is copied), so it is about 40 MB.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper


def main(models):
    src = next(Path(models).rglob("encoder_taps_mixed_int8_fp16w.onnx"), None)
    if src is None:
        sys.exit(f"encoder_taps_mixed_int8_fp16w.onnx not found under {models}: download it first with python get_models.py {models} (without --cpu)")
    dst = src.with_name("encoder_taps_gpu.onnx")
    m = onnx.load(str(src), load_external_data=False); g = m.graph
    for name, v in (("_c0", 0.0), ("_c255", 255.0)):
        g.initializer.append(numpy_helper.from_array(np.array(v, np.float32), name))
    g.initializer.append(numpy_helper.from_array(np.array([1, 63, 63], np.int64), "_tile_shape"))
    mk = helper.make_node; new = []; n_dq = n_mm = n_tile = 0
    for n in g.node:
        p = n.name + "_g"
        if n.op_type == "DynamicQuantizeLinear":
            x = n.input[0]; y, sc, zp = n.output
            new += [mk("ReduceMax", [x], [p + "_mx"], keepdims=0, name=p + "_rmx"), mk("ReduceMin", [x], [p + "_mn"], keepdims=0, name=p + "_rmn"),
                    mk("Max", [p + "_mx", "_c0"], [p + "_mx0"], name=p + "_mx0n"), mk("Min", [p + "_mn", "_c0"], [p + "_mn0"], name=p + "_mn0n"),
                    mk("Sub", [p + "_mx0", p + "_mn0"], [p + "_rg"], name=p + "_rgn"), mk("Div", [p + "_rg", "_c255"], [sc], name=p + "_sc"),
                    mk("Div", [p + "_mn0", sc], [p + "_z0"], name=p + "_z0n"), mk("Neg", [p + "_z0"], [p + "_z1"], name=p + "_z1n"),
                    mk("Round", [p + "_z1"], [p + "_z2"], name=p + "_z2n"), mk("Clip", [p + "_z2", "_c0", "_c255"], [p + "_z3"], name=p + "_z3n"),
                    mk("Cast", [p + "_z3"], [zp], to=T.UINT8, name=p + "_zp"),
                    mk("Div", [x, sc], [p + "_q0"], name=p + "_q0n"), mk("Round", [p + "_q0"], [p + "_q1"], name=p + "_q1n"),
                    mk("Add", [p + "_q1", p + "_z3"], [p + "_q2"], name=p + "_q2n"), mk("Clip", [p + "_q2", "_c0", "_c255"], [p + "_q3"], name=p + "_q3n"),
                    mk("Cast", [p + "_q3"], [y], to=T.UINT8, name=p + "_qy")]
            n_dq += 1
        elif n.op_type == "MatMulInteger":
            a, b, za, zb = n.input
            new += [mk("Cast", [a], [p + "_af"], to=T.FLOAT, name=p + "_ca"), mk("Cast", [za], [p + "_zf"], to=T.FLOAT, name=p + "_cz"),
                    mk("Sub", [p + "_af", p + "_zf"], [p + "_a0"], name=p + "_sa"), mk("Cast", [b], [p + "_bf"], to=T.FLOAT, name=p + "_cb"),
                    mk("Cast", [zb], [p + "_bzf"], to=T.FLOAT, name=p + "_cbz"), mk("Sub", [p + "_bf", p + "_bzf"], [p + "_b0"], name=p + "_sb"),
                    mk("MatMul", [p + "_a0", p + "_b0"], list(n.output), name=p + "_mm")]
            n_mm += 1
        elif n.op_type == "Tile" and n.output[0] == "/Tile_output_0":
            new += [mk("Cast", [n.input[0]], [p + "_f"], to=T.FLOAT, name=p + "_cf"), mk("Expand", [p + "_f", "_tile_shape"], [p + "_e"], name=p + "_ex"),
                    mk("Cast", [p + "_e"], list(n.output), to=T.BOOL, name=p + "_cb")]
            n_tile += 1
        else:
            new.append(n)
    assert (n_dq, n_mm, n_tile) == (99, 126, 1), (n_dq, n_mm, n_tile)
    del g.node[:]; g.node.extend(new)
    onnx.save(m, str(dst))                                           # initializers keep pointing at the shipped .data file next to it
    print(f"wrote {dst} ({dst.stat().st_size / 1e6:.0f} MB): {n_dq} quantisers, {n_mm} integer matmuls, {n_tile} tile rewritten")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models")
