# 05 · Edge Quantization Benchmark

Real, measured latency/throughput/model-size numbers across three ONNX Runtime configurations — a
systems-level validation report, standing in for an edge-deployment benchmark since no physical edge device
(Jetson/Pi) was available.

- **`python/build_model.py`** — constructs a small ONNX CNN directly with `onnx.helper` (4x strided
  conv+ReLU blocks -> global average pool -> 2 dense layers -> 1000-way head, 334,152 params). No PyTorch, no
  pretrained-weight download — weights are random-initialized, which is legitimate for *this* benchmark since
  latency/memory depend on architecture and numeric precision, not weight values.
- **`python/benchmark.py`** — runs and times 3 configs: FP32 with graph optimization disabled, FP32 with ORT's
  `ORT_ENABLE_ALL` graph optimization, and INT8 dynamic quantization (scoped to the dense/Gemm layers — see
  caveat below) + graph optimization. Writes `python/demo_output.json` (also copied to `web/data/benchmark_results.json`).
- **`web/index.html`** — loads and visualizes the real JSON results. Nothing on this page is a mock number.

## Measured results (this exact run, CPU-only, no GPU available)

| config | p50 latency | p95 latency | throughput | model size |
|---|---|---|---|---|
| FP32, no graph opt | 0.190 ms | 0.461 ms | 5276 fps | 1.28 MB |
| FP32, graph opt | 0.172 ms | 0.178 ms | 5819 fps | 1.28 MB |
| INT8, quantized | 0.168 ms | 0.207 ms | 5936 fps | 0.50 MB |

**Honest caveat:** INT8 quantization only covers the `MatMul`/`Gemm` (dense) layers — the convolutional layers
stayed FP32. This onnxruntime build's CPU kernel registry doesn't implement `ConvInteger`, which is what
dynamic quantization emits for `Conv` ops (there's no fused dynamic `QLinearConv` in the ONNX spec — only
static/QAT quantization produces that). Scoping quantization to dense layers is also a real, common
edge-deployment choice, not just a workaround forced by this environment.

## Run it

```bash
pip install -r python/requirements.txt
python python/build_model.py
python python/benchmark.py
```
