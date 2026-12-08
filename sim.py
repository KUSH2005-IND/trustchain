"""TrustChain simulator: synthetic loan applicants seen through 4 imperfect sources.

Design rules
- Reproducible: the same seed gives the same applicants, outcomes and noise. Drift only
  changes the readings, never the random draws, so a drift run and a clean run share
  every applicant and every outcome up to the drift onset.
- Every variable is reported by exactly 3 sources, so one faulty source can be outvoted.
- Drift is silent: a drifting source keeps returning plausible, in-range values.
- Outcomes (default / no default) become known `outcome_delay` steps after the decision.

Units: income is thousand rupees per month, debt_ratio is 0..1, history_years is years.
All data is synthetic; say so in the README.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VARS = ("income", "debt_ratio", "history_years")

# Per source: probability the whole source is missing for an applicant, then for each
# variable it reports: (bias, noise sigma).
#   income:        bias and sigma are in log space (multiplicative error)
#   debt_ratio and history_years: bias and sigma are additive
SOURCES = {
    "declared": {"missing": 0.05,
                 "income": (0.10, 0.12), "debt_ratio": (-0.05, 0.08), "history_years": (1.0, 2.0)},
    "bank":     {"missing": 0.15,
                 "income": (0.0, 0.04), "debt_ratio": (0.0, 0.03), "history_years": (0.0, 1.0)},
    "bureau":   {"missing": 0.10,
                 "debt_ratio": (0.0, 0.05), "history_years": (0.0, 0.5)},
    "employer": {"missing": 0.30,
                 "income": (0.0, 0.08)},
}
SOURCE_NAMES = tuple(SOURCES)
SOURCE_VARS = {s: tuple(v for v in VARS if v in spec) for s, spec in SOURCES.items()}

# Hidden default model (logistic). The intercept sets the base default rate (~20%).
INTERCEPT = -1.55
W_DEBT, W_INCOME, W_HISTORY = 4.0, -1.0, -0.10


FAULT_KINDS = ("drift", "noise", "stuck")


@dataclass
class Drift:
    """A silent fault in one source. The source keeps returning plausible values.

    kind "drift"  (magnitude m, at full ramp): the source turns optimistic
      income x exp(+m) (m=0.4 -> about +49%), debt_ratio -0.2*m, history_years +3.0*m,
      noise x (1 + 2*|m|)
    kind "noise": no bias, noise x (1 + 10*|m|)   (m=0.2 -> x3)
    kind "stuck": the source freezes at one stale reading, the value it gave for the first
                  applicant after the fault began (magnitude is ignored). Freezing at the
                  population mean would be a benign fault (it only shrinks the fused estimate).

    The fault ramps in over `ramp` steps and, if `end` is set, is gone from step `end` on.
    """
    source: str
    start: int
    magnitude: float = 0.4
    ramp: int = 20
    kind: str = "drift"
    end: int | None = None

    def level(self, step: int) -> float:
        if step < self.start or (self.end is not None and step >= self.end):
            return 0.0
        return min(1.0, (step - self.start + 1) / self.ramp)


@dataclass
class Batch:
    """What the decision system sees at one step. No hidden truth in here."""
    step: int
    ids: np.ndarray
    readings: dict  # source -> variable -> float array (NaN means the source is missing)

    def available(self, source: str) -> np.ndarray:
        return ~np.isnan(self.readings[source][SOURCE_VARS[source][0]])


class Simulator:
    def __init__(self, seed: int = 0, n_steps: int = 120, batch_size: int = 50,
                 outcome_delay: int = 30, drifts: list[Drift] | None = None,
                 shift_at: int | None = None, shift_delta: float = 0.0):
        self.seed = seed
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.outcome_delay = outcome_delay
        self.drifts: list[Drift] = list(drifts or [])
        # Concept shift: from step `shift_at` the world gets riskier (default-model intercept += shift_delta).
        # It changes outcomes only; no source can see it, so only outcome feedback can notice it.
        self.shift_at, self.shift_delta = shift_at, shift_delta
        self._rng = np.random.default_rng(seed)
        self._batches: list[Batch] = []
        self._truth: list[dict] = []
        self._frozen: dict = {}      # (source, variable) -> stale value of a stuck source

    # ---- drift control -------------------------------------------------------------
    def add_drift(self, source: str, start: int | None = None, magnitude: float = 0.4,
                  ramp: int = 20, kind: str = "drift", end: int | None = None) -> Drift:
        """Add a silent fault to a source. start=None means 'from the next step to be generated'."""
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}; choose from {SOURCE_NAMES}")
        if kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind {kind!r}; choose from {FAULT_KINDS}")
        generated = len(self._batches)
        if start is None:
            start = generated
        if start < generated:
            raise ValueError(f"step {start} is already generated (next is {generated})")
        d = Drift(source, start, magnitude, ramp, kind, end)
        self.drifts.append(d)
        return d

    def end_faults(self, source: str | None = None, at: int | None = None) -> int:
        """Repair: faults of `source` (or all) that are still running end at step `at`
        (default: the next step to be generated). Returns how many faults were ended."""
        at = len(self._batches) if at is None else at
        n = 0
        for d in self.drifts:
            if (source is None or d.source == source) and (d.end is None or d.end > at):
                d.end = max(at, d.start)
                n += 1
        return n

    def _amount(self, source: str, step: int, kind: str) -> float:
        """Sum of level * magnitude over this source's faults of one kind."""
        return sum(d.level(step) * d.magnitude for d in self.drifts if d.source == source and d.kind == kind)

    def _stuck_level(self, source: str, step: int) -> float:
        return max([d.level(step) for d in self.drifts if d.source == source and d.kind == "stuck"] or [0.0])

    # ---- generation ----------------------------------------------------------------
    def _generate_next(self) -> None:
        step = len(self._batches)
        n = self.batch_size
        rng = self._rng

        income = np.exp(rng.normal(np.log(45.0), 0.5, n))
        debt_ratio = np.clip(rng.beta(2.0, 5.0, n), 0.01, 0.95)
        history = np.clip(rng.gamma(3.0, 2.5, n), 0.5, 30.0)

        logit = (INTERCEPT
                 + W_DEBT * (debt_ratio - 0.29)
                 + W_INCOME * np.log(income / 45.0)
                 + W_HISTORY * (history - 7.5))
        if self.shift_at is not None and step >= self.shift_at:
            logit = logit + self.shift_delta
        p_default = 1.0 / (1.0 + np.exp(-logit))
        default = rng.random(n) < p_default

        readings: dict = {}
        for s, spec in SOURCES.items():
            missing = rng.random(n) < spec["missing"]      # drawn first, always
            d = self._amount(s, step, "drift")
            dn = self._amount(s, step, "noise")
            stuck = self._stuck_level(s, step)
            if stuck == 0:
                for v in SOURCE_VARS[s]:
                    self._frozen.pop((s, v), None)               # a repaired sensor forgets its stale value
            readings[s] = {}
            for v in SOURCE_VARS[s]:
                bias, sigma = spec[v]
                z = rng.standard_normal(n)                   # drawn always, fault or not
                sig = sigma * (1.0 + 2.0 * abs(d) + 10.0 * abs(dn))
                if v == "income":
                    val = income * np.exp(bias + d + sig * z)
                elif v == "debt_ratio":
                    val = np.clip(debt_ratio + bias - 0.2 * d + sig * z, 0.0, 1.0)
                else:
                    val = np.clip(history + bias + 3.0 * d + sig * z, 0.0, None)
                if stuck > 0:                                # freeze toward one stale reading, no new draws
                    frozen = self._frozen.setdefault((s, v), float(val[0]))
                    if v == "income":
                        val = np.exp((1 - stuck) * np.log(val) + stuck * np.log(frozen))
                    else:
                        val = (1 - stuck) * val + stuck * frozen
                readings[s][v] = np.where(missing, np.nan, val)

        ids = step * n + np.arange(n)
        self._batches.append(Batch(step, ids, readings))
        self._truth.append({"income": income, "debt_ratio": debt_ratio, "history_years": history,
                            "p_default": p_default, "default": default})

    def _ensure(self, step: int) -> None:
        if step < 0:
            raise IndexError("step must be >= 0")
        while len(self._batches) <= step:
            self._generate_next()

    # ---- public API ----------------------------------------------------------------
    def batch(self, step: int) -> Batch:
        """The applicants and source readings at `step` (what the system may see)."""
        self._ensure(step)
        return self._batches[step]

    def revealed(self, step: int):
        """Outcomes that become known at `step`: (ids, default 0/1) of the batch decided
        `outcome_delay` steps earlier, or None if there is none yet."""
        src = step - self.outcome_delay
        if src < 0:
            return None
        self._ensure(src)
        return self._batches[src].ids, self._truth[src]["default"].astype(int)

    def truth(self, step: int) -> dict:
        """Hidden ground truth. For evaluation and plots only, never as a model input."""
        self._ensure(step)
        return self._truth[step]


if __name__ == "__main__":
    sim = Simulator(seed=0)
    b = sim.batch(0)
    print("step 0, first 5 applicants")
    for s in SOURCE_NAMES:
        print(f"  {s:9s}", {v: np.round(b.readings[s][v][:5], 2).tolist() for v in SOURCE_VARS[s]})
    print("true income :", np.round(sim.truth(0)["income"][:5], 1).tolist())
