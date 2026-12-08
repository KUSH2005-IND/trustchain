"""Acceptance checks for sim.py. Run: python check_sim.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from sim import SOURCE_NAMES, SOURCE_VARS, Simulator

SEED, ONSET, DRIFT_SOURCE, MAGNITUDE = 1, 60, "bank", 0.4
INCOME_SOURCES = ("declared", "bank", "employer")

clean = Simulator(seed=SEED)
drift = Simulator(seed=SEED)
drift.add_drift(DRIFT_SOURCE, start=ONSET, magnitude=MAGNITUDE)
steps = range(clean.n_steps)


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


# 1. Reproducible, and drift only changes readings from the onset ------------------------
for t in range(ONSET):
    for s in SOURCE_NAMES:
        for v in SOURCE_VARS[s]:
            assert same(clean.batch(t).readings[s][v], drift.batch(t).readings[s][v]), (t, s, v)
for t in steps:
    assert same(clean.truth(t)["default"], drift.truth(t)["default"])
print("OK  same seed gives identical data before the drift onset, and identical outcomes always")

# 2. Outcomes arrive after the delay -----------------------------------------------------
d = clean.outcome_delay
assert clean.revealed(d - 1) is None
ids, y = clean.revealed(d)
assert ids[0] == 0 and len(ids) == clean.batch_size
print(f"OK  outcomes of step 0 are revealed at step {d}")

# 3. Base rates ---------------------------------------------------------------------------
default_rate = np.mean([clean.truth(t)["default"].mean() for t in steps])
print(f"    default rate: {default_rate:.1%}")
for s in SOURCE_NAMES:
    miss = np.mean([1 - clean.batch(t).available(s).mean() for t in steps])
    print(f"    {s:9s} missing {miss:.0%}")


# 4. Does the drift show up? Income residual vs the median of all three sources ---------
def income_residuals(sim):
    """Per step: mean log-ratio of each income source to the median of the three."""
    out = np.full((len(INCOME_SOURCES), sim.n_steps), np.nan)
    for t in steps:
        arr = np.stack([sim.batch(t).readings[s]["income"] for s in INCOME_SOURCES])
        ok = ~np.isnan(arr).any(axis=0)            # applicants seen by all three
        if ok.sum() < 5:
            continue
        logs = np.log(arr[:, ok])
        out[:, t] = (logs - np.median(logs, axis=0)).mean(axis=1)
    return out


r_clean, r_drift = income_residuals(clean), income_residuals(drift)
late = slice(ONSET + 20, None)  # after the ramp
print(f"\nMean log income residual (vs median of 3 sources), steps {ONSET + 20}+ :")
print(f"    {'source':9s} {'clean':>8s} {'drifted':>8s}")
for i, s in enumerate(INCOME_SOURCES):
    print(f"    {s:9s} {np.nanmean(r_clean[i, late]):8.3f} {np.nanmean(r_drift[i, late]):8.3f}")

shift = np.nanmean(r_drift[1, late]) - np.nanmean(r_clean[1, late])
others = [abs(np.nanmean(r_drift[i, late]) - np.nanmean(r_clean[i, late])) for i in (0, 2)]
assert shift > 0.15, "bank drift should be clearly visible"
assert max(others) < shift / 2, "other sources should barely move"
print(f"OK  bank residual shifts by {shift:.2f}; the other two move by at most {max(others):.2f}")

# 5. Plot ---------------------------------------------------------------------------------
Path("results").mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, r, title in ((axes[0], r_clean, "no drift"), (axes[1], r_drift, f"{DRIFT_SOURCE} drifts from step {ONSET}")):
    for i, s in enumerate(INCOME_SOURCES):
        ax.plot(np.convolve(np.nan_to_num(r[i]), np.ones(5) / 5, mode="same"), label=s)
    ax.axvline(ONSET, color="k", ls="--", lw=1)
    ax.set_title(title)
    ax.set_xlabel("step")
axes[0].set_ylabel("log income residual")
axes[0].legend()
fig.tight_layout()
fig.savefig("results/sim_check.png", dpi=120)
print("\nsaved results/sim_check.png")
