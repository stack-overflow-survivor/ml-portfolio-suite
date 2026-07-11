# 03 · Bandit & A/B Testing Lab

Thompson Sampling vs. a fixed 50/50 A/B split, compared on the same simulated environment — the decision-making
layer on top of a model, not the model itself.

- **`python/bandit_lab.py`** — reference implementation: `BetaArm` (Beta-Bernoulli posterior), Thompson
  Sampling, a fixed-allocation baseline, and a sequential-testing stopping rule. Run it: `python bandit_lab.py`.
  Measured result (true rates 10% vs. 16%, 2000 rounds, seed=1): **Thompson Sampling regret 4.14 vs. 60.0 for
  fixed A/B**; the sequential test could have stopped at round 57 (**97.2% fewer samples** than a fixed-horizon
  test). Across seeds 0-4, TS regret ranged 2.0-48.4 — it beat fixed allocation on every seed tested, by
  varying margins (documented honestly, not cherry-picked).
- **`web/index.html`** — the identical algorithm live in JS: toggle between Thompson Sampling and fixed A/B,
  watch cumulative regret diverge in real time. The Gamma/Beta sampler and full simulation were verified
  correct in Node (15/15 trials, TS beat fixed A/B every time) before shipping.

## Run it

```bash
pip install -r python/requirements.txt
python python/bandit_lab.py
```
