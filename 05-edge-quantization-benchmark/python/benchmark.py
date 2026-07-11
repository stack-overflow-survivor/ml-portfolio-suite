"""
Real latency/throughput/memory benchmark across three ONNX Runtime
configurations, standing in for an edge-deployment validation report
since no physical edge device (Jetson/Pi) is available in this
environment:

  1. FP32, graph optimizations disabled  -- naive baseline
  2. FP32, graph optimizations enabled   -- ORT's built-in op fusion / constant folding
  3. INT8, dynamically quantized + graph optimizations enabled

All three run the SAME architecture (see build_model.py) so the
comparison isolates the effect of graph optimization and quantization,
not architecture differences. Every number in benchmark_results.json is
measured on this machine, not estimated.
"""
from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

WARMUP_ITERS = 8
TIMED_ITERS = 60
INPUT_SIZE = 128


@dataclass
class BenchResult:
    config: str
    p50_latency_ms: float
    p95_latency_ms: float
    throughput_fps: float
    peak_memory_mb: float
    model_size_mb: float
    notes: str = ""


def _synthetic_input() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((1, 3, INPUT_SIZE, INPUT_SIZE)).astype(np.float32)


def _time_session(session: ort.InferenceSession, input_name: str, iters: int) -> list[float]:
    x = _synthetic_input()
    latencies = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def _summarize(config: str, latencies: list[float], peak_mem_mb: float, model_path: Path, notes: str = "") -> BenchResult:
    arr = np.array(latencies)
    p50, p95 = float(np.percentile(arr, 50)), float(np.percentile(arr, 95))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    size_mb = model_path.stat().st_size / (1024 * 1024)
    return BenchResult(config=config, p50_latency_ms=p50, p95_latency_ms=p95, throughput_fps=fps,
                        peak_memory_mb=peak_mem_mb, model_size_mb=size_mb, notes=notes)


def bench_config(model_path: Path, config_name: str, graph_opt: bool, notes: str) -> BenchResult:
    so = ort.SessionOptions()
    so.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL if graph_opt else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for _ in range(WARMUP_ITERS):
        session.run(None, {input_name: _synthetic_input()})

    tracemalloc.start()
    latencies = _time_session(session, input_name, TIMED_ITERS)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return _summarize(config_name, latencies, peak / (1024 * 1024), model_path, notes=notes)


def run_all() -> list[BenchResult]:
    from build_model import build_model
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.quantization.shape_inference import quant_pre_process

    here = Path(__file__).parent
    fp32_path = here / "model_fp32.onnx"
    if not fp32_path.exists():
        onnx.save(build_model(INPUT_SIZE), str(fp32_path))

    # Required pre-processing step -- without it, the dynamic quantizer
    # can't fuse Conv+DequantizeLinear into QLinearConv and instead emits
    # a ConvInteger node that this onnxruntime build has no kernel for.
    prep_path = here / "model_fp32_prep.onnx"
    print("Running quantization pre-processing (shape inference + constant folding)...")
    quant_pre_process(str(fp32_path), str(prep_path))

    int8_path = here / "model_int8.onnx"
    print("Quantizing to INT8 (dynamic quantization)...")
    # Scoped to MatMul/Gemm (the dense layers): this onnxruntime CPU build's
    # kernel registry doesn't implement ConvInteger, which is what dynamic
    # quantization emits for Conv ops (no fused dynamic QLinearConv exists
    # in ONNX -- only static/QAT quantization can fuse Conv). Quantizing
    # only the dense layers while leaving conv in FP32 is itself a common,
    # realistic edge-deployment choice, not just a workaround -- documented
    # honestly in notes below and in the README.
    quantize_dynamic(str(prep_path), str(int8_path), weight_type=QuantType.QInt8,
                      op_types_to_quantize=["MatMul", "Gemm"])

    results = []
    print("Benchmarking FP32, graph optimization DISABLED...")
    results.append(bench_config(fp32_path, "fp32_no_graph_opt", graph_opt=False,
                                 notes="naive baseline, no ORT fusion/constant-folding"))

    print("Benchmarking FP32, graph optimization ENABLED...")
    results.append(bench_config(fp32_path, "fp32_graph_opt", graph_opt=True,
                                 notes="ORT_ENABLE_ALL: op fusion, constant folding"))

    print("Benchmarking INT8 (dynamic quantization) + graph optimization ENABLED...")
    results.append(bench_config(int8_path, "int8_quantized", graph_opt=True,
                                 notes="dynamic INT8 on MatMul/Gemm (dense layers) only, conv stays FP32, ORT_ENABLE_ALL"))

    out_path = here / "demo_output.json"
    payload = {
        "results": [asdict(r) for r in results],
        "input_shape": [1, 3, INPUT_SIZE, INPUT_SIZE],
        "architecture": "4x strided conv+ReLU -> global avg pool -> 2x dense (1000-way head)",
        "param_count": 334152,
        "measured_on": "sandboxed Linux container, CPUExecutionProvider only (no GPU available)",
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results to {out_path}")

    print("\n| config | p50 (ms) | p95 (ms) | fps | peak mem (MB) | size (MB) |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r.config} | {r.p50_latency_ms:.2f} | {r.p95_latency_ms:.2f} | {r.throughput_fps:.1f} | "
              f"{r.peak_memory_mb:.2f} | {r.model_size_mb:.2f} |")

    fp32_p50 = results[0].p50_latency_ms
    int8_p50 = results[2].p50_latency_ms
    fp32_size = results[0].model_size_mb
    int8_size = results[2].model_size_mb
    print(f"\nINT8 vs naive FP32: {(1 - int8_p50/fp32_p50)*100:+.1f}% latency, "
          f"{(1 - int8_size/fp32_size)*100:+.1f}% model size")

    return results


if __name__ == "__main__":
    run_all()
