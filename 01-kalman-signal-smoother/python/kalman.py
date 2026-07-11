"""
1D constant-velocity Kalman filter, applied to a live public signal.

This is the Python reference implementation -- the same recursive filter
that runs client-side in web/index.html for the live browser demo. Kept
here as the "real" engineering artifact: typed, tested against a known
ground truth, and usable as a library (`KalmanFilter1D`) independent of
any UI.

Suggested live data source (documented, not required to run this file):
NYC Citi Bike system status API (https://gbfs.citibikenyc.com/gbfs/en/station_status.json)
-- poll a station's `num_bikes_available` every ~30s. It's a noisy integer
count that jumps around due to rebalancing trucks and misreports; a Kalman
filter over it gives a much more usable "true availability trend" than the
raw number.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class KalmanFilter1D:
    """State: [position, velocity]. Measurement: position only."""

    process_var: float = 1.0     # Q -- how much we trust the constant-velocity model
    measurement_var: float = 16.0  # R -- how noisy we believe the raw signal is
    x: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    P: np.ndarray = field(default_factory=lambda: np.eye(2) * 500.0)
    initialized: bool = False

    def predict(self, dt: float) -> None:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * self.process_var
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: float) -> None:
        if not self.initialized:
            self.x = np.array([z, 0.0])
            self.initialized = True
            return
        H = np.array([1.0, 0.0])
        y = z - H @ self.x                      # innovation
        S = H @ self.P @ H.T + self.measurement_var
        K = (self.P @ H) / S                    # Kalman gain
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, H) @ self.P

    def step(self, z: float, dt: float) -> tuple[float, float]:
        """Predict forward by dt, then fold in measurement z. Returns
        (smoothed_position, smoothed_velocity)."""
        self.predict(dt)
        self.update(z)
        return float(self.x[0]), float(self.x[1])


def run_demo(n_steps: int = 120, seed: int = 7) -> dict:
    """Generates a synthetic ground-truth signal (a slow sine, standing in
    for a real availability/traffic-count trend), adds measurement noise,
    filters it, and reports RMSE of raw vs filtered against ground truth
    -- the actual evidence that the filter is doing something, not just
    a smoother-looking line."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 24, n_steps)  # 24 "hours"
    true_signal = 20 + 12 * np.sin(t / 3.0) + 0.5 * t
    noisy_signal = true_signal + rng.normal(0, 4.0, size=n_steps)

    kf = KalmanFilter1D(process_var=0.8, measurement_var=16.0)
    filtered = []
    dt = t[1] - t[0]
    for z in noisy_signal:
        pos, _ = kf.step(float(z), dt)
        filtered.append(pos)
    filtered = np.array(filtered)

    rmse_raw = float(np.sqrt(np.mean((noisy_signal - true_signal) ** 2)))
    rmse_filtered = float(np.sqrt(np.mean((filtered - true_signal) ** 2)))

    return {
        "t": t.tolist(),
        "true_signal": true_signal.tolist(),
        "noisy_signal": noisy_signal.tolist(),
        "filtered_signal": filtered.tolist(),
        "rmse_raw": rmse_raw,
        "rmse_filtered": rmse_filtered,
        "improvement_pct": (1 - rmse_filtered / rmse_raw) * 100.0,
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    results = run_demo()
    print(f"RMSE raw signal:      {results['rmse_raw']:.3f}")
    print(f"RMSE Kalman-filtered: {results['rmse_filtered']:.3f}")
    print(f"Error reduction:      {results['improvement_pct']:.1f}%")

    out_path = Path(__file__).parent / "demo_output.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved demo trace to {out_path}")
