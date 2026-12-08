"""experiment.py - five ways to fuse the same evidence, scored the way a live system would be.

Methods (all see the same applicants and readings)
  static      every source counts equally
  median      median of the available sources (the obvious robust baseline)
  soft        trust-weighted, but a bad source is only down-weighted
  quarantine  trust-weighted, and a flagged source is dropped from fusion (trust.py)
  oracle      equal weights without the faulty source, from the moment the fault starts
              (knows the answer: an upper bound, not a real system)

Rules of the evaluation
  * Decisions are made at decision time with what the system knew then, stored, and scored only
    when their outcome arrives DELAY steps later (no look-ahead).
  * The metric is expected cost per applicant (approving a defaulter costs most), because plain
    error at a 0.5 cut-off is nearly blind when ~20% default. The costs are assumptions.
  * Intervals are bootstrapped over seeds, one value per seed.
  * Seeds are split: DEV seeds (0-9) were used while building; TEST seeds (100-119) are for the
    numbers you report. Do not tune on the TEST seeds.

Run:  python experiment.py             TEST seeds, 20 of them (about 10-20 minutes)
      python experiment.py dev [n]     DEV seeds, default 10 (for development only)
"""
import io
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from engine import (BAND, COST_ABSTAIN, COST_APPROVE_DEFAULT, COST_DECLINE_GOOD, THRESHOLD,
                    DecisionEngine, decision_cost, readings_at)
from sim import SOURCE_NAMES, Simulator
from trust import TrustTracker

N_STEPS, BATCH, DELAY, WARMUP, ONSET, RAMP = 120, 50, 30, 20, 40, 10
FAULTY = "bank"
METHODS = ("static", "median", "soft", "quarantine", "oracle")
CONDITIONS = (("none", 0.0), ("drift", 0.4), ("drift", 0.8), ("drift", 1.2), ("noise", 0.2), ("stuck", 1.0))
HEADLINE = ("drift", 0.8)
COLOURS = {"static": "#c0392b", "median": "#d68910", "soft": "#7f8c8d", "quarantine": "#2471a3", "oracle": "#1e8449"}
DEV_SEEDS, TEST_SEEDS = range(0, 10), range(100, 120)
POST = slice(ONSET, N_STEPS - DELAY)      # decision steps from fault onset, incl. detection lag


def label(cond):
    kind, mag = cond
    return "no fault" if kind == "none" else f"{kind} {mag:g}"


def run_seed(seed, kind, magnitude, end=None):
    sim = Simulator(seed=seed, n_steps=N_STEPS, batch_size=BATCH, outcome_delay=DELAY)
    if kind != "none":
        sim.add_drift(FAULTY, start=ONSET, magnitude=magnitude, ramp=RAMP, kind=kind, end=end)
    tr_soft = TrustTracker(warmup=WARMUP, quarantine=False)
    tr_q = TrustTracker(warmup=WARMUP, quarantine=True)
    kw = dict(approve_threshold=THRESHOLD, abstain_band=BAND)
    engines = {"static": DecisionEngine(tr_q, mode="static", **kw),
               "median": DecisionEngine(tr_q, mode="median", **kw),
               "soft": DecisionEngine(tr_soft, mode="adaptive", **kw),
               "quarantine": DecisionEngine(tr_q, mode="adaptive", **kw),
               "oracle": DecisionEngine(tr_q, mode="oracle", **kw)}

    batches = [sim.batch(i) for i in range(WARMUP)]            # commissioning: clean, labelled
    truths = [sim.truth(i) for i in range(WARMUP)]
    for b in batches:
        tr_soft.observe(b)
        tr_q.observe(b)
    real, sys.stdout = sys.stdout, io.StringIO()
    try:
        for e in engines.values():
            e.train(batches, truths)
    finally:
        sys.stdout = real

    r = {f"{m}_{k}": np.full(N_STEPS, np.nan) for m in METHODS for k in ("cost", "abs")}
    r["trust_q"] = np.full((N_STEPS, len(SOURCE_NAMES)), np.nan)
    pending = {}
    for i in range(WARMUP, N_STEPS):
        batch = sim.batch(i)
        tr_soft.observe(batch)
        tr_q.observe(batch)
        r["trust_q"][i] = [tr_q.trust(s) for s in SOURCE_NAMES]
        fault_on = kind != "none" and i >= ONSET and (end is None or i < end)
        engines["oracle"].oracle_exclude = {FAULTY} if fault_on else set()

        rd = [readings_at(batch, j) for j in range(len(batch.ids))]
        pending[i] = {m: e.decide_many(rd) for m, e in engines.items()}   # decide NOW, score later

        rev, src = sim.revealed(i), i - DELAY
        if rev is None or src not in pending:
            continue
        _, outcomes = rev
        decided = pending.pop(src)
        for m in METHODS:
            ds = decided[m]
            r[f"{m}_cost"][src] = np.mean([decision_cost(d["decision"], int(o)) for d, o in zip(ds, outcomes)])
            r[f"{m}_abs"][src] = np.mean([d["decision"] == "abstain" for d in ds])
    r["events"] = tr_q.events
    return r


def boot_ci(values, n_boot=2000, seed=0):
    x = np.asarray([v for v in values if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return float(x.mean()), *np.percentile(means, [2.5, 97.5])


def band(runs, key):
    arr = np.array([r[key] for r in runs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # steps with no outcomes yet are all-NaN
        return (np.nanmean(arr, axis=0), np.nanpercentile(arr, 2.5, axis=0), np.nanpercentile(arr, 97.5, axis=0))


def detection(r, kind):
    """(detected the right source, delay in steps, quarantined the wrong source or too early)."""
    ev = [e for e in r["events"] if e["event"] == "quarantined"]
    if kind == "none":
        return None, None, bool(ev)
    right = [e for e in ev if e["source"] == FAULTY and e["step"] >= ONSET]
    wrong = any(e["source"] != FAULTY or e["step"] < ONSET for e in ev)
    return bool(right), (right[0]["step"] - ONSET if right else None), wrong


def main(seeds):
    os.makedirs("results", exist_ok=True)
    seeds = list(seeds)
    results = {}
    for cond in CONDITIONS:
        print(f"{label(cond):10s}: ", end="", flush=True)
        results[cond] = []
        for s in seeds:
            results[cond].append(run_seed(s, *cond))
            print(".", end="", flush=True)
        print(" done")

    cost = lambda cond, m: [np.nanmean(r[f"{m}_cost"][POST]) for r in results[cond]]
    print(f"\n{len(seeds)} seeds; {FAULTY} faulty from step {ONSET} (ramp {RAMP}); decision steps {POST.start}-"
          f"{POST.stop - 1}, scored when the outcome arrives. Policy: decline above p(default) {THRESHOLD}, review "
          f"band {BAND}. Costs: approve a defaulter {COST_APPROVE_DEFAULT}, decline a good applicant "
          f"{COST_DECLINE_GOOD}, abstain {COST_ABSTAIN} (assumptions).")
    print("\nExpected cost per applicant (lower is better)")
    print(f"{'condition':10s} " + " ".join(f"{m:>10s}" for m in METHODS))
    for cond in CONDITIONS:
        print(f"{label(cond):10s} " + " ".join(f"{np.mean(cost(cond, m)):10.3f}" for m in METHODS))

    print("\nCost saved by quarantine, with 95% bootstrap CI over seeds (positive = quarantine is better)")
    print(f"{'condition':10s} {'vs static':>26s} {'vs median':>26s} {'vs soft':>26s}")
    gaps = {}
    for cond in CONDITIONS:
        q = np.array(cost(cond, "quarantine"))
        row = []
        for m in ("static", "median", "soft"):
            gaps[(cond, m)] = boot_ci(np.array(cost(cond, m)) - q)
            mu, lo, hi = gaps[(cond, m)]
            row.append(f"{mu:+7.3f} [{lo:+.3f},{hi:+.3f}]")
        print(f"{label(cond):10s} " + " ".join(f"{x:>26s}" for x in row))

    print("\nDetection by trust.py (quarantine of the right source, using no labels)")
    print(f"{'condition':10s} {'detected':>9s} {'median delay':>13s} {'wrong/early':>12s}")
    for cond in CONDITIONS:
        det = [detection(r, cond[0]) for r in results[cond]]
        wrong = sum(d[2] for d in det)
        if cond[0] == "none":
            print(f"{label(cond):10s} {'-':>9s} {'-':>13s} {wrong:>9d}/{len(seeds)}")
            continue
        hit = [d for d in det if d[0]]
        delay = f"{np.median([d[1] for d in hit]):.0f} steps" if hit else "n/a"
        print(f"{label(cond):10s} {len(hit):>6d}/{len(seeds)} {delay:>13s} {wrong:>9d}/{len(seeds)}")

    # Figure 1: cost over decision step, headline fault, with the clean reference
    steps = np.arange(N_STEPS)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m in METHODS:
        mean, lo, hi = band(results[HEADLINE], f"{m}_cost")
        ax.plot(steps, mean, color=COLOURS[m], lw=2.2 if m in ("static", "quarantine") else 1.4,
                ls="--" if m in ("static", "oracle") else "-", label=m)
        if m in ("static", "quarantine"):
            ax.fill_between(steps, lo, hi, color=COLOURS[m], alpha=0.12)
    mean, _, _ = band(results[("none", 0.0)], "quarantine_cost")
    ax.plot(steps, mean, color="k", ls=":", lw=1.3, label="quarantine, no fault (reference)")
    ax.axvline(ONSET, color="k", lw=1, alpha=0.5)
    ax.set_xlim(WARMUP, N_STEPS - DELAY - 1)
    ax.set_xlabel("decision step"); ax.set_ylabel("expected cost per applicant (scored when the outcome arrives)")
    ax.set_title(f"{FAULTY} {label(HEADLINE)} from step {ONSET}: five fusion methods, {len(seeds)} seeds")
    ax.legend(ncol=2); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig("results/cost_over_time.png", dpi=150)

    # Figure 2: where quarantine helps, per condition
    conds = [c for c in CONDITIONS if c[0] != "none"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, m in enumerate(("static", "median", "soft")):
        x = np.arange(len(conds)) + (k - 1) * 0.22
        mu = [gaps[(c, m)][0] for c in conds]
        err = [[gaps[(c, m)][0] - gaps[(c, m)][1] for c in conds], [gaps[(c, m)][2] - gaps[(c, m)][0] for c in conds]]
        ax.errorbar(x, mu, yerr=err, fmt="o", capsize=3, color=COLOURS[m], label=f"vs {m}")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([label(c) for c in conds])
    ax.set_ylabel("cost saved by quarantine (above 0 = quarantine better)")
    ax.set_title("Where quarantine helps (95% bootstrap CI over seeds)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig("results/gap_by_condition.png", dpi=150)

    # Figure 3: source trust through one run of the headline fault
    r0 = results[HEADLINE][0]
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, s in enumerate(SOURCE_NAMES):
        ax.plot(steps, r0["trust_q"][:, k], lw=2.2 if s == FAULTY else 1.4, label=s)
    ax.axvline(ONSET, color="k", ls=":", lw=1.3, label="fault starts")
    for e in r0["events"]:
        ax.axvline(e["step"], color="r", ls="--", lw=1.1)
        ax.annotate(f"{e['source']} {e['event']}", (e["step"], 1.02), rotation=90, va="bottom", fontsize=8, color="r")
    ax.set_xlim(WARMUP, N_STEPS - 1); ax.set_ylim(0, 1.15)
    ax.set_xlabel("step"); ax.set_ylabel("trust"); ax.legend(loc="lower left"); ax.grid(alpha=0.3)
    ax.set_title(f"Source trust with quarantine (seed {seeds[0]}): the other sources stay trusted")
    fig.tight_layout(); fig.savefig("results/trust_states.png", dpi=150)
    print("\nSaved results/cost_over_time.png, gap_by_condition.png, trust_states.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "dev":
        n = int(args[1]) if len(args) > 1 else 10
        print("DEV seeds: used while building. Do not report these numbers.\n")
        main(range(0, n))
    else:
        n = int(args[0]) if args else len(TEST_SEEDS)
        print("TEST seeds: untouched during development.\n")
        main(range(100, 100 + n))
