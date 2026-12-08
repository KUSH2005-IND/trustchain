"""Acceptance checks for trust.py. Run: python check_trust.py"""
import numpy as np

from sim import SOURCES, SOURCE_NAMES, SOURCE_VARS, VARS, Simulator
from trust import VAR_SOURCES, TrustTracker

ONSET, MAGNITUDE, N_SEEDS = 60, 0.4, 20


def run(seed, drift_source=None, magnitude=MAGNITUDE):
    """Feed one simulated stream to a tracker; return the per-step history."""
    sim = Simulator(seed=seed)
    if drift_source:
        sim.add_drift(drift_source, start=ONSET, magnitude=magnitude)
    tr, hist = TrustTracker(), []
    for t in range(sim.n_steps):
        tr.observe(sim.batch(t))
        hist.append(({s: tr.ms[s] for s in SOURCE_NAMES}, tr.culprit()))
    return tr, hist


# 1. Commissioning recovers the true noise levels and offsets ---------------------------
tr, _ = run(1)
print("Noise sigma learned without labels (estimated / true):")
for v in VARS:
    row = []
    for s in VAR_SOURCES[v]:
        true = SOURCES[s][v][1]
        row.append(f"{s} {tr.noise[(s, v)]:.3f}/{true:.3f}")
    print(f"  {v:14s}", "   ".join(row))
print("Offsets of each source vs the consensus, income (log space):",
      {s: round(tr.bias[(s, 'income')], 3) for s in VAR_SOURCES['income']})

# 2. Trajectory for one run: bank drifts from step 60 ------------------------------------
_, hist = run(1, "bank")
print(f"\nSeed 1, bank drifts from step {ONSET}: EW mean z^2 (1 = healthy)")
print("  step " + " ".join(f"{s:>9s}" for s in SOURCE_NAMES) + "   culprit")
for t in range(20, 120, 10):
    ms, c = hist[t]
    print(f"  {t:4d} " + " ".join(f"{ms[s]:9.2f}" for s in SOURCE_NAMES) + f"   {c}")

# 3. Detection, attribution and false alarms over many seeds ----------------------------
false_alarms = 0
for seed in range(N_SEEDS):
    _, h = run(seed)
    false_alarms += any(c is not None for _, c in h)
print(f"\nClean runs with a false alarm: {false_alarms}/{N_SEEDS}")

print(f"\nDrift magnitude {MAGNITUDE} from step {ONSET}, {N_SEEDS} seeds each:")
print(f"  {'source':9s} {'detected':>9s} {'right culprit':>14s} {'median delay':>13s} {'innocent trust at end':>22s}")
for src in SOURCE_NAMES:
    delays, right, innocents = [], 0, []
    for seed in range(N_SEEDS):
        tr, h = run(seed, src)
        first = next((t for t in range(ONSET, len(h)) if h[t][1] is not None), None)
        if first is not None:
            delays.append(first - ONSET)
            right += h[first][1] == src
        innocents.append(min(tr.trust(s) for s in SOURCE_NAMES if s != src))
    med = f"{np.median(delays):.0f} steps" if delays else "n/a"
    print(f"  {src:9s} {len(delays):>6d}/{N_SEEDS} {right:>11d}/{N_SEEDS} {med:>13s} {np.mean(innocents):>22.2f}")
