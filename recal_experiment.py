"""recal_experiment.py - does learning from arrived outcomes improve confidence?

Question (the statement asks for it): "compare predicted outcome with actual outcome; update future
decision confidence". Both systems below fuse with trust + quarantine. One of them also feeds every
arrived outcome (raw probability, what happened) into a recalibrator that corrects later probabilities.

Scenarios (bank source unless stated)
  none        nothing goes wrong
  shift       from step 40 the world gets riskier (default model intercept +0.8). No source can see
              this, so the label-free trust tracker is blind to it: only outcomes can reveal it.
  drift       bank drifts by 0.8 from step 40 (quarantine already handles this; checks nothing breaks)

Outcomes arrive 10 steps after the decision (the long 30-step delay of experiment.py would leave too
little room after the shift). Decisions are scored by cost and by calibration error (ECE) of p(default).
DEV seeds 0-9 while building, TEST seeds 100-119 for the numbers you report.

Run:  python recal_experiment.py           TEST seeds
      python recal_experiment.py dev       DEV seeds
"""
import io, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from engine import (BAND, THRESHOLD, DecisionEngine, OutcomeRecalibrator, calc_ece, decision_cost, readings_at)
from experiment import boot_ci
from sim import Simulator
from trust import TrustTracker

N_STEPS, BATCH, DELAY, WARMUP, ONSET, RAMP = 160, 50, 10, 20, 40, 10
SHIFT = 0.8
SCENARIOS = ("none", "shift", "drift")
POST = slice(ONSET, N_STEPS - DELAY)
LATE = slice(ONSET + 40, N_STEPS - DELAY)      # after the recalibrator has had time to see the shift
DEV_SEEDS, TEST_SEEDS = range(0, 10), range(100, 120)


def run_seed(seed, scenario):
    kw = {"shift_at": ONSET, "shift_delta": SHIFT} if scenario == "shift" else {}
    sim = Simulator(seed=seed, n_steps=N_STEPS, batch_size=BATCH, outcome_delay=DELAY, **kw)
    if scenario == "drift":
        sim.add_drift("bank", start=ONSET, magnitude=0.8, ramp=RAMP)
    tr = TrustTracker(warmup=WARMUP, quarantine=True)
    ek = dict(approve_threshold=THRESHOLD, abstain_band=BAND)
    engines = {"no feedback": DecisionEngine(tr, mode="adaptive", **ek),
               "outcome feedback": DecisionEngine(tr, mode="adaptive", recal=OutcomeRecalibrator(), **ek)}
    batches = [sim.batch(i) for i in range(WARMUP)]
    truths = [sim.truth(i) for i in range(WARMUP)]
    for b in batches:
        tr.observe(b)
    real, sys.stdout = sys.stdout, io.StringIO()
    try:
        for e in engines.values():
            e.train(batches, truths)
    finally:
        sys.stdout = real

    out = {m: {"cost": np.full(N_STEPS, np.nan), "p": [[] for _ in range(N_STEPS)], "y": [[] for _ in range(N_STEPS)]}
           for m in engines}
    pending = {}
    for i in range(WARMUP, N_STEPS):
        batch = sim.batch(i)
        tr.observe(batch)
        rd = [readings_at(batch, j) for j in range(len(batch.ids))]
        pending[i] = {m: e.decide_many(rd) for m, e in engines.items()}
        rev, src = sim.revealed(i), i - DELAY
        if rev is None or src not in pending:
            continue
        outcomes = rev[1]
        decided = pending.pop(src)
        for m, e in engines.items():
            ds = decided[m]
            out[m]["cost"][src] = np.mean([decision_cost(d["decision"], int(o)) for d, o in zip(ds, outcomes)])
            for d, o in zip(ds, outcomes):
                if d["p_default"] is not None:
                    out[m]["p"][src].append(d["p_default"]); out[m]["y"][src].append(int(o))
            e.learn_from_outcomes(ds, outcomes)       # the outcomes arrive NOW, after the decisions were made
    return out


def summarise(run, m, win):
    cost = float(np.nanmean(run[m]["cost"][win]))
    p = np.concatenate([np.array(x) for x in run[m]["p"][win.start:win.stop] if len(x)])
    y = np.concatenate([np.array(x) for x in run[m]["y"][win.start:win.stop] if len(x)])
    return cost, calc_ece(y, p), float(np.mean(p) - np.mean(y))     # cost, ECE, mean(p) - observed rate


def main(seeds):
    os.makedirs("results", exist_ok=True)
    seeds = list(seeds); res = {}
    for sc in SCENARIOS:
        print(f"{sc:6s}: ", end="", flush=True)
        res[sc] = []
        for s in seeds:
            res[sc].append(run_seed(s, sc)); print(".", end="", flush=True)
        print(" done")
    M0, M1 = "no feedback", "outcome feedback"
    print(f"\n{len(seeds)} seeds; outcomes arrive {DELAY} steps after the decision; world changes at step {ONSET}.")
    for name, win in (("whole period after step 40", POST), (f"late (decision steps {LATE.start}-{LATE.stop - 1})", LATE)):
        print(f"\n--- {name} ---")
        print(f"{'scenario':8s} {'':16s} {'cost':>7s} {'ECE':>7s} {'mean p - actual':>16s}   saving from feedback (cost, 95% CI)    ECE gain (95% CI)")
        for sc in SCENARIOS:
            a = [summarise(r, M0, win) for r in res[sc]]
            b = [summarise(r, M1, win) for r in res[sc]]
            dc = boot_ci(np.array([x[0] for x in a]) - np.array([x[0] for x in b]))
            de = boot_ci(np.array([x[1] for x in a]) - np.array([x[1] for x in b]))
            for k, (nm, v) in enumerate(((M0, a), (M1, b))):
                tail = f"   {dc[0]:+.3f} [{dc[1]:+.3f},{dc[2]:+.3f}]   {de[0]:+.3f} [{de[1]:+.3f},{de[2]:+.3f}]" if k else ""
                print(f"{sc if k == 0 else '':8s} {nm:16s} {np.mean([x[0] for x in v]):7.3f} {np.mean([x[1] for x in v]):7.3f} "
                      f"{np.mean([x[2] for x in v]):+16.3f}{tail}")

    # figure: ECE over time (rolling 5-step window) in the shift scenario
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for m, c in ((M0, "#c0392b"), (M1, "#2471a3")):
        curves = []
        for r in res["shift"]:
            e = []
            for t in range(WARMUP, N_STEPS - DELAY - 4):
                p = np.concatenate([np.array(x) for x in r[m]["p"][t:t + 5] if len(x)])
                y = np.concatenate([np.array(x) for x in r[m]["y"][t:t + 5] if len(x)])
                e.append(abs(np.mean(p) - np.mean(y)))
            curves.append(e)
        curves = np.array(curves); x = np.arange(WARMUP, N_STEPS - DELAY - 4)
        ax.plot(x, curves.mean(0), color=c, label=m)
        ax.fill_between(x, np.percentile(curves, 2.5, 0), np.percentile(curves, 97.5, 0), color=c, alpha=0.15)
    ax.axvline(ONSET, color="k", lw=1, alpha=0.5)
    ax.set_xlabel("decision step"); ax.set_ylabel("|mean predicted p(default) - actual default rate|, 5-step window")
    ax.set_title(f"World gets riskier at step {ONSET} (invisible to every source): {len(seeds)} seeds")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig("results/outcome_feedback_calibration.png", dpi=150)
    print("\nSaved results/outcome_feedback_calibration.png")


if __name__ == "__main__":
    dev = len(sys.argv) > 1 and sys.argv[1] == "dev"
    print("DEV seeds: used while building. Do not report these numbers.\n" if dev else "TEST seeds: untouched during development.\n")
    main(DEV_SEEDS if dev else TEST_SEEDS)
