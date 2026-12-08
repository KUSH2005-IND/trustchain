"""Acceptance checks for quarantine and recovery in trust.py.

Run: python check_quarantine.py            (10 development seeds, 0-9)
     python check_quarantine.py 20         (20 seeds)

These are development seeds. The final numbers in experiment.py use different seeds.
"""
import sys

import numpy as np

from sim import SOURCE_NAMES, Simulator
from trust import TrustTracker

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
ONSET, RAMP, STEPS = 40, 10, 140
FAULTS = (("drift", 0.4), ("drift", 0.8), ("noise", 0.2), ("stuck", 1.0))


def run(seed, source=None, kind="drift", mag=0.8, end=None):
    sim = Simulator(seed=seed, n_steps=STEPS, batch_size=50)
    if source:
        sim.add_drift(source, start=ONSET, magnitude=mag, ramp=RAMP, kind=kind, end=end)
    tr, trust = TrustTracker(warmup=20), []
    for t in range(STEPS):
        tr.observe(sim.batch(t))
        trust.append([tr.trust(s) for s in SOURCE_NAMES])
    return tr, np.array(trust)


# 1. Clean data: nothing may be quarantined --------------------------------------------
fa = sum(bool(run(seed)[0].events) for seed in range(N))
print(f"Clean runs with any quarantine: {fa}/{N}")

# 2. Each source x fault kind -----------------------------------------------------------
print(f"\n{N} seeds, fault from step {ONSET} (ramp {RAMP}); detection = quarantined the RIGHT source")
print(f"{'source':9s} {'fault':12s} {'detected':>9s} {'wrong':>6s} {'median delay':>13s} {'innocent min trust':>19s}")
for src in SOURCE_NAMES:
    for kind, mag in FAULTS:
        hit, wrong, delays, inn = 0, 0, [], []
        for seed in range(N):
            tr, trust = run(seed, src, kind, mag)
            ev = [e for e in tr.events if e["event"] == "quarantined"]
            if any(e["source"] == src and e["step"] >= ONSET for e in ev):
                hit += 1
                first = next(e for e in ev if e["source"] == src and e["step"] >= ONSET)
                delays.append(first["step"] - ONSET)
                t0 = first["step"] + 1
                inn.append(min(trust[t0:, [k for k, s in enumerate(SOURCE_NAMES) if s != src]].min(axis=1)))
            wrong += any(e["source"] != src or e["step"] < ONSET for e in ev)
        med = f"{np.median(delays):.0f} steps" if delays else "n/a"
        mt = f"{np.mean(inn):.2f}" if inn else "n/a"
        print(f"{src:9s} {kind + ' ' + format(mag, 'g'):12s} {hit:>6d}/{N} {wrong:>6d} {med:>13s} {mt:>19s}")

# 3. Recovery: the fault ends, the source must come back --------------------------------
END = 80
print(f"\nRecovery: drift 0.8 on each source from step {ONSET}, repaired at step {END}")
print(f"{'source':9s} {'readmitted':>11s} {'median steps after repair':>26s}")
for src in SOURCE_NAMES:
    ok, lag = 0, []
    for seed in range(N):
        tr, _ = run(seed, src, "drift", 0.8, end=END)
        re = [e for e in tr.events if e["event"] == "readmitted" and e["source"] == src and e["step"] >= END]
        if re:
            ok += 1
            lag.append(re[0]["step"] - END)
    print(f"{src:9s} {ok:>8d}/{N} {(str(int(np.median(lag))) if lag else 'n/a'):>26s}")
