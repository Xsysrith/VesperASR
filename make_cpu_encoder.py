"""Write encoder_taps_cpu.onnx (+ .data) next to the shipped encoder: the same network with its float16 matrix weights stored as int8.

  python make_cpu_encoder.py MODELS_DIR        (needs the `onnx` package)

On a CPU the encoder is limited by how fast its weights are read from memory, and ONNX Runtime expands float16 weights to float32. This stores
the 93 matrix weights that were still in float16 as 8-bit blocks of 32 values, each with its own scale, and replaces their MatMul with
ONNX Runtime's MatMulNBits, which computes them in int8. The other 126 matrix products are int8 already; the convolutions stay as they are.
About 1.1x faster and up to 1.4 GB less RAM. Outputs are close to the shipped encoder's, not equal: word error rate 12.55% against 12.68% on
20 minutes of hand-transcribed conversation. The GPU does not use this file.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

BITS, BLOCK = 8, 32
INT8_COMPUTE = 4          # MatMulNBits accuracy_level: int8 compute (ONNX Runtime has no float compute for 8-bit weights)


def pack(weight):
    """(inputs, outputs) float matrix -> (codes (outputs, blocks, BLOCK) uint8 around 128, one scale per block)"""
    rows = weight.T                                       # MatMulNBits takes (outputs, inputs)
    outputs, inputs = rows.shape
    blocks = -(-inputs // BLOCK)
    padded = np.zeros((outputs, blocks * BLOCK), np.float32)
    padded[:, :inputs] = rows
    padded = padded.reshape(outputs, blocks, BLOCK)
    scale = np.abs(padded).max(-1) / 127.0
    scale[scale == 0] = 1.0
    codes = np.clip(np.round(padded / scale[..., None]) + 128, 0, 255).astype(np.uint8)
    return codes, scale.reshape(-1).astype(np.float32)


def main(models):
    source = next(Path(models).rglob("encoder_taps_mixed_int8_fp16w.onnx"), None)
    if source is None:
        sys.exit(f"encoder_taps_mixed_int8_fp16w.onnx not found under {models}: download it first with python get_models.py {models}")
    target = source.with_name("encoder_taps_cpu.onnx")
    model = onnx.load(str(source))
    graph = model.graph

    # each float16 weight reaches its MatMul through a Cast to float32
    weights = {tensor.name: tensor for tensor in graph.initializer}
    casts = {node.output[0]: node.input[0] for node in graph.node if node.op_type == "Cast" and node.input[0] in weights}
    shapes, nodes, count = {}, [], 0
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in casts:
            nodes.append(node)
            continue
        name = casts[node.input[1]]
        if name not in shapes:
            weight = numpy_helper.to_array(weights[name]).astype(np.float32)
            codes, scale = pack(weight)
            graph.initializer.extend([numpy_helper.from_array(codes, name + "_q"), numpy_helper.from_array(scale, name + "_s")])
            shapes[name] = weight.shape
        inputs, outputs = shapes[name]
        nodes.append(helper.make_node("MatMulNBits", [node.input[0], name + "_q", name + "_s"], list(node.output), name=node.name,
                                      domain="com.microsoft", K=inputs, N=outputs, bits=BITS, block_size=BLOCK, accuracy_level=INT8_COMPUTE))
        count += 1
    assert count == 93, count

    # drop the casts and float16 weights that nothing reads any more
    used = {name for node in nodes for name in node.input}
    nodes = [node for node in nodes if not (node.op_type == "Cast" and node.output[0] not in used)]
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in graph.node for name in node.input}
    initializers = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))

    for old in (target, target.with_name(target.name + ".data")):          # the .data file is appended to, so start clean
        old.unlink(missing_ok=True)
    onnx.save(model, str(target), save_as_external_data=True, all_tensors_to_one_file=True, location=target.name + ".data")
    size = target.stat().st_size + target.with_name(target.name + ".data").stat().st_size
    print(f"wrote {target} and .data ({size / 1e6:.0f} MB): {count} matrix products now 8-bit")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models")
