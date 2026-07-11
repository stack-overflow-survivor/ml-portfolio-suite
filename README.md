---
title: ml-portfolio-suite
emoji: 🧭
colorFrom: blue
colorTo: purple
sdk: static
pinned: false
short_description: "Five live ML demos: Kalman, CV, bandits, CLIP, quantization"
---

# ml-portfolio-suite

Five small, focused ML/algorithm projects, each built to demonstrate one specific skill well rather than one
big project trying to demonstrate everything. Every project has a real Python reference implementation and a
live browser demo you can interact with — no fake data, no scripted animations passed off as "live."

**Live demo (this whole site, once deployed):** `https://huggingface.co/spaces/<your-username>/ml-portfolio-suite`
**Source:** `https://github.com/data-geek-astronomy/ml-portfolio-suite`

## The five projects

| # | Project | What it demonstrates | Live |
|---|---------|----------------------|------|
| 01 | [Kalman Signal Smoother](01-kalman-signal-smoother/) | Classical estimation theory / signal processing | [demo](01-kalman-signal-smoother/web/index.html) |
| 02 | [Live Vision Object Counter](02-vision-object-counter/) | Real-time computer vision, privacy-preserving (on-device) | [demo](02-vision-object-counter/web/index.html) |
| 03 | [Bandit & A/B Testing Lab](03-bandit-ab-lab/) | Decision systems: Thompson Sampling vs. fixed A/B, sequential testing | [demo](03-bandit-ab-lab/web/index.html) |
| 04 | [Zero-Shot Image Search](04-multimodal-image-search/) | Multimodal embeddings (CLIP), zero-shot, in-browser inference | [demo](04-multimodal-image-search/web/index.html) |
| 05 | [Edge Quantization Benchmark](05-edge-quantization-benchmark/) | Systems-level deployment: measured latency/throughput/model-size across FP32/INT8 | [demo](05-edge-quantization-benchmark/web/index.html) |

## Design

One shared design system (`shared/theme.css`) — typography, spacing, shadows, motion — with each project setting
its own accent color by overriding a handful of CSS variables. Same visual family, five distinct identities.

## What's real vs. what's a demo shortcut (read this before trusting any number)

- **Project 01 (Kalman filter):** Python reference (`python/kalman.py`) run for real — 46.4% RMSE reduction on
  a synthetic noisy-signal trace, reproducible by running the script. The live demo reimplements the identical
  filter in JS, verified in Node to reduce error vs. the raw signal before shipping.
- **Project 02 (vision counter):** Live demo uses TensorFlow.js + COCO-SSD, genuinely live in-browser
  inference on your webcam or an uploaded photo — nothing simulated. Python reference uses YOLOv8n
  (`ultralytics`), which needs network access to download pretrained weights on first run.
- **Project 03 (bandit lab):** Python reference run for real: Thompson Sampling regret 4.14 vs. 60.0 for fixed
  A/B (same 2000-round simulation, true rates 10% vs. 16%). Documented honestly that this varies by random
  seed (regret ranged 2.0-48.4 across 5 seeds tested) — Thompson Sampling won on every seed, just by varying
  margins. The Beta/Gamma sampler and full simulation were also verified correct in Node before shipping.
- **Project 04 (CLIP search):** Live demo runs a real ONNX export of CLIP (`Xenova/clip-vit-base-patch32`) via
  `@huggingface/transformers`, fully client-side — genuinely live, not precomputed. Could not be tested inside
  a headless build sandbox (no real browser available there); relies on the model loading correctly in your
  browser on first open. If it doesn't load, check the browser console — it's the one demo in this suite not
  verified end-to-end before shipping.
- **Project 05 (quantization benchmark):** Fully real, run in a sandboxed Linux container with no GPU
  (CPUExecutionProvider only). Model weights are random-initialized (legitimate for latency/memory
  benchmarking — performance depends on architecture and precision, not weight values). INT8 quantization is
  scoped to the dense (MatMul/Gemm) layers only; convolutional layers stayed FP32 because this ONNX Runtime
  build's CPU kernels don't implement `ConvInteger` (what dynamic quantization emits for Conv ops) — documented
  in the project's own README, not hidden.

## Repo layout

```
ml-portfolio-suite/
├── index.html                      # landing page linking all 5 demos
├── shared/theme.css                # shared design system
├── 01-kalman-signal-smoother/
│   ├── python/kalman.py            # reference implementation + demo_output.json
│   └── web/index.html              # live browser demo
├── 02-vision-object-counter/
│   ├── python/counter.py
│   └── web/index.html
├── 03-bandit-ab-lab/
│   ├── python/bandit_lab.py
│   └── web/index.html
├── 04-multimodal-image-search/
│   ├── python/clip_search.py
│   └── web/index.html
└── 05-edge-quantization-benchmark/
    ├── python/build_model.py       # constructs ONNX graph, no PyTorch/download needed
    ├── python/benchmark.py         # runs the real benchmark
    └── web/index.html              # visualizes data/benchmark_results.json
```

## Running locally

Each project's Python script is standalone:

```bash
cd 0X-project-name/python
pip install -r requirements.txt   # if present
python <script>.py
```

Each project's web demo is a static page — serve the whole repo root with any static file server so relative
paths to `shared/theme.css` resolve correctly:

```bash
cd ml-portfolio-suite
python3 -m http.server 8000
# then open http://localhost:8000
```

Opening a `web/index.html` file directly via `file://` will NOT work for projects 02/04 (camera permissions
and ES module imports both require an http(s) origin) — always serve over HTTP, even locally.
