# 01 · Kalman Signal Smoother

A constant-velocity Kalman filter smoothing a noisy signal in real time. This is the classical
signal-processing / estimation-theory piece — the part most ML portfolios skip in favor of neural networks.

- **`python/kalman.py`** — reference `KalmanFilter1D` implementation. Run it: `python kalman.py`. Produces a
  synthetic noisy trace, filters it, and reports RMSE raw vs. filtered. Measured result: **46.4% RMSE
  reduction**, saved to `python/demo_output.json`.
- **`web/index.html`** — the identical filter reimplemented in JavaScript, running live against a simulated
  streaming signal with adjustable process/measurement noise. Verified in Node before shipping (see repo root
  README for details) — the JS implementation reliably reduces error vs. the raw signal.

## Suggested real data source (not wired up, documented as a next step)

NYC Citi Bike's public system status feed (`https://gbfs.citibikenyc.com/gbfs/en/station_status.json`) gives a
noisy `num_bikes_available` count per station that jumps around due to rebalancing trucks — a good real-world
stand-in for the synthetic signal used in the demo.

## Run it

```bash
pip install -r python/requirements.txt
python python/kalman.py
```
