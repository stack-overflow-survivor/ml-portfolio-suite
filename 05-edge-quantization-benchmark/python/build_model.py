"""
Builds a small ONNX CNN directly with onnx.helper -- no PyTorch, no
pretrained weight download. Weights are random-initialized, which is
intentional and legitimate for THIS benchmark: latency, throughput, and
memory footprint depend on the architecture (op types, tensor shapes,
FLOPs) and numeric precision, not on what the weight *values* are. A
random-init conv stack has identical performance characteristics to a
trained one of the same shape.

Architecture: a lightweight edge-style vision backbone --
4 strided conv+ReLU blocks -> global average pool -> 2 dense layers ->
1000-way classification head. Comparable in spirit to a MobileNet-class
model used for on-device inference.
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper


def _rand_weight(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fan_in = np.prod(shape[1:]) if len(shape) > 1 else shape[0]
    std = np.sqrt(2.0 / fan_in)  # He init, matches what a real trained conv net would use
    return (rng.standard_normal(shape) * std).astype(np.float32)


def build_model(input_size: int = 128) -> onnx.ModelProto:
    initializers = []
    nodes = []

    def conv_block(name, x_name, in_ch, out_ch, stride, seed):
        w = _rand_weight((out_ch, in_ch, 3, 3), seed)
        b = np.zeros(out_ch, dtype=np.float32)
        w_name, b_name = f"{name}_W", f"{name}_B"
        initializers.append(helper.make_tensor(w_name, TensorProto.FLOAT, w.shape, w.flatten()))
        initializers.append(helper.make_tensor(b_name, TensorProto.FLOAT, b.shape, b.flatten()))
        conv_out = f"{name}_conv"
        relu_out = f"{name}_relu"
        nodes.append(helper.make_node("Conv", [x_name, w_name, b_name], [conv_out],
                                       kernel_shape=[3, 3], strides=[stride, stride], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [conv_out], [relu_out]))
        return relu_out

    def dense(name, x_name, in_dim, out_dim, seed, relu=True):
        w = _rand_weight((in_dim, out_dim), seed)
        b = np.zeros(out_dim, dtype=np.float32)
        w_name, b_name = f"{name}_W", f"{name}_B"
        initializers.append(helper.make_tensor(w_name, TensorProto.FLOAT, w.shape, w.flatten()))
        initializers.append(helper.make_tensor(b_name, TensorProto.FLOAT, b.shape, b.flatten()))
        gemm_out = f"{name}_gemm"
        nodes.append(helper.make_node("Gemm", [x_name, w_name, b_name], [gemm_out]))
        if relu:
            relu_out = f"{name}_relu"
            nodes.append(helper.make_node("Relu", [gemm_out], [relu_out]))
            return relu_out
        return gemm_out

    x = conv_block("block1", "input", 3, 16, 2, seed=1)
    x = conv_block("block2", x, 16, 32, 2, seed=2)
    x = conv_block("block3", x, 32, 64, 2, seed=3)
    x = conv_block("block4", x, 64, 64, 1, seed=4)

    nodes.append(helper.make_node("GlobalAveragePool", [x], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))

    x = dense("fc1", "flat", 64, 256, seed=5, relu=True)
    logits = dense("fc2", x, 256, 1000, seed=6, relu=False)

    graph = helper.make_graph(
        nodes,
        "edge_vision_backbone",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, input_size, input_size])],
        [helper.make_tensor_value_info(logits, TensorProto.FLOAT, [1, 1000])],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="ml-portfolio-suite", opset_imports=[helper.make_opsetid("", 17)])
    # Pin IR version explicitly -- the locally installed `onnx` package
    # defaults to the newest IR version it knows about, which can be newer
    # than what the installed `onnxruntime` supports. IR version 10 is
    # compatible with opset 17 and broadly supported.
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    from pathlib import Path

    model = build_model()
    out_path = Path(__file__).parent / "model_fp32.onnx"
    onnx.save(model, str(out_path))

    n_params = sum(np.prod(t.dims) for t in model.graph.initializer)
    print(f"Built ONNX model: {n_params:,} parameters, saved to {out_path}")
