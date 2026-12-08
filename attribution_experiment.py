"""attribution_experiment.py - do the OUTCOMES point at the faulty source?

Uses only arrived outcomes (feedback.py / attribution.py), no trust scores. For each fault we record when
the outcome-based test first names the right source, and whether it ever names a wrong one.
Compare with trust.py, which needs no labels and quarantines within a few steps: this is the slower,
independent confirmation. App-like settings: 25 applicants per step, outcomes arrive 5 steps later.

Run:  python attribution_experiment.py        TEST seeds (100-119)
      python attribution_experiment.py dev    DEV seeds (0-9)
"""
import io, sys
import numpy as np

from engine import DecisionEngine, readings_at
from experiment import boot_ci
from feedback import FeedbackLoop
from sim import Simulator
from trust import TrustTracker

B, D, W, ONSET, N = 25, 5, 20, 40, 150
FAULTY = "bank"
CONDS = (("none", 0.0), ("drift", 0.4), ("drift", 0.8), ("drift", 1.2), ("noise", 0.2), ("stuck", 1.0))
DEV, TEST = range(0, 10), range(100, 120)


def run(seed, kind, mag):
    sim = Simulator(seed=seed, n_steps=N, batch_size=B, outcome_delay=D)
    if kind != "none":
        sim.add_drift(FAULTY, start=ONSET, magnitude=mag, ramp=10, kind=kind)
    tr = TrustTracker(warmup=W); eng = DecisionEngine(tr); fb = FeedbackLoop()
    bs = [sim.batch(i) for i in range(W)]; ts = [sim.truth(i) for i in range(W)]
    for b in bs:
        tr.observe(b)
    real, sys.stdout = sys.stdout, io.StringIO(); eng.train(bs, ts); sys.stdout = real
    first_right, wrong, harm_at_end = None, False, None
    for i in range(W, N):
        tr.observe(sim.batch(i))
        rev = sim.revealed(i)
        if rev is None:
            continue
        bb = sim.batch(i - D)
        fb.update_batch(eng, [readings_at(bb, j) for j in range(len(bb.ids))], rev[1], i)
        c = fb.get_culprit()
        if c == FAULTY and i >= ONSET and first_right is None:
            first_right = i - ONSET
        if c is not None and (c != FAULTY or kind == "none"):
            wrong = True
    return first_right, wrong, fb.stats()


def main(seeds):
    seeds = list(seeds)
    print(f"{len(seeds)} seeds; {FAULTY} faulty from step {ONSET}; {B} applicants/step, outcomes after {D} steps; "
          f"culprit = mean harm > {FeedbackLoop().z} standard errors above 0 (>= {FeedbackLoop().min_n} scored applicants)\n")
    print(f"{'condition':10s} {'named right':>12s} {'median delay':>13s} {'wrong source named':>19s} {'mean harm, faulty':>18s} {'mean harm, others':>18s}")
    for kind, mag in CONDS:
        r = []
        for s in seeds:
            r.append(run(s, kind, mag)); print(".", end="", flush=True)
        print("\r", end="")
        hit = [x[0] for x in r if x[0] is not None]
        wrong = sum(x[1] for x in r)
        hf = np.mean([x[2][FAULTY]["harm"] for x in r])
        ho = np.mean([x[2][s]["harm"] for x in r for s in x[2] if s != FAULTY])
        name = "no fault" if kind == "none" else f"{kind} {mag:g}"
        right = "-" if kind == "none" else f"{len(hit)}/{len(seeds)}"
        delay = f"{np.median(hit):.0f} steps" if hit else "-"
        print(f"{name:10s} {right:>12s} {delay:>13s} {wrong:>15d}/{len(seeds)} {hf:+18.4f} {ho:+18.4f}")


if __name__ == "__main__":
    dev = len(sys.argv) > 1 and sys.argv[1] == "dev"
    print("DEV seeds: used while building. Do not report these numbers.\n" if dev else "TEST seeds: untouched during development.\n")
    main(DEV if dev else TEST)
