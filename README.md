---
title: ml-portfolio-suite
emoji: 🧭
colorFrom: blue
colorTo: purple
sdk: static
pinned: false
short_description: "Five live ML demos: Kalman, CV, bandits, CLIP, quantization"
---

# Machine Learning Portfolio Suite

Presents five machine learning demos with Python implementations and live browser interfaces.

**Status:** Demo suite | **Stack:** Python, HTML, JavaScript | **Run:** `python3 -m http.server 8000`

[Core Capabilities](#core-capabilities) · [What Is Real](#what-is-real) · [Quickstart](#quickstart) · [Project Structure](#project-structure)

## Core Capabilities

* **Kalman signal smoother**: Filters a noisy signal with a classical Kalman filter in Python and in the browser.
* **Vision object counter**: Counts objects with a browser vision model and a Python reference script.
* **Bandit testing lab**: Compares Thompson Sampling against a fixed split test in one simulation.
* **Image search**: Searches images with CLIP embeddings through a Python script and a browser demo.
* **Quantization benchmark**: Measures latency, throughput, and model size for FP32 and INT8 graphs.

## What Is Real

Each project pairs a Python reference implementation with a browser page. Recorded demo outputs sit beside the Python code where a run produced them.

* **Kalman filter**: The recorded Python run cut error against the raw noisy trace, and the browser page reimplements the same filter in JavaScript.
* **Vision counter**: The browser demo runs TensorFlow.js with COCO SSD on a webcam or an uploaded photo. The Python reference uses YOLOv8n and downloads weights on first run.
* **Bandit lab**: The recorded run favored Thompson Sampling over the fixed split, and the margin moved with the random seed across repeated runs.
* **Image search**: The browser demo loads an ONNX export of CLIP and runs it on the client. This demo was not verified in a real browser before shipping, so check the console if the model fails to load.
* **Quantization benchmark**: Timings come from a CPU only container run. Weights are randomly initialized, which suits latency and size measurement, and INT8 covers the dense layers only.

## Quickstart

Serve the repo root so relative paths to the shared theme resolve, then open the landing page.

```bash
python3 -m http.server 8000
```

Open `http://localhost:8000` in a browser. Each Python script also runs on its own from its project folder after installing that folder requirements file.

## Project Structure

```text
index.html                              Landing page for the five demos
shared/theme.css                        Shared design system
01-kalman-signal-smoother/              Kalman filter demo
02-vision-object-counter/               Object counting demo
03-bandit-ab-lab/                       Bandit and split testing demo
04-multimodal-image-search/             CLIP image search demo
05-edge-quantization-benchmark/         FP32 and INT8 benchmark demo
```

Each project folder holds a `python` folder with the reference implementation and a `web` folder with the browser demo.

## Limits And Next Steps

* **Demo scope**: Numbers come from small recorded runs on synthetic or sample inputs, not production traffic.
* **Next step**: Verify the CLIP browser demo in a real browser and record the result in its project folder.

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
