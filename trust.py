"""trust.py - label-free source reliability: detect, quarantine, recover.

Idea
  Every variable is reported by exactly 3 sources, so one faulty source can be outvoted.

  1. Commissioning (first `warmup` steps, assumed clean): learn each source's constant
     bias and noise level (noise by the three-cornered-hat method), and the spread of
     each source's residual against the others in every situation we may later be in.
  2. Detection: with nothing quarantined, each source is scored against the MEDIAN of the
     three bias-corrected readings, z = residual / healthy spread. An exponentially
     weighted mean of z^2 per source is about 1 when healthy and rises when it departs.
     trust = 1 / max(1, ms).
  3. Quarantine: when one source stays above `alarm` for `hold` steps it is quarantined,
     i.e. its fusion weight becomes 0 (precision() returns 0). The other sources' scores
     are reset, because evidence gathered while the bad source was still inside the
     consensus is contaminated (this is why innocent trust used to dip).
  4. While a source is quarantined, the others are scored WITHOUT it (against each other),
     and the quarantined source is still watched against the remaining consensus.
  5. Recovery: after `readmit_hold` consecutive steps with ms below `readmit_ms` the
     source is readmitted.

Limits (say them in the README)
  - Needs three sources per variable; one fault at a time is quarantined.
  - With one source quarantined, the two remaining sources of a variable can only be
    compared with each other, so a second simultaneous fault cannot be attributed.
  - A fault already present during commissioning is learned as "normal".
  - Common-mode error (all sources wrong the same way) is invisible without outcomes;
    that is what the outcome loop in feedback.py is for.
  - Quarantine=False keeps the old soft behaviour (trust only down-weights) for comparison.
"""
from __future__ import annotations

import numpy as np

from sim import SOURCE_NAMES, SOURCE_VARS, VARS

VAR_SOURCES = {v: tuple(s for s in SOURCE_NAMES if v in SOURCE_VARS[s]) for v in VARS}
for _v, _srcs in VAR_SOURCES.items():
    assert len(_srcs) == 3, f"{_v} needs exactly 3 sources"


def to_space(var: str, x):
    """Income errors are multiplicative, so work in log space; the rest is additive."""
    return np.log(x) if var == "income" else x


class TrustTracker:
    def __init__(self, warmup: int = 20, alpha: float = 0.2, alarm: float = 3.0, hold: int = 2,
                 quarantine: bool = True, readmit_ms: float = 1.5, readmit_hold: int = 15):
        self.warmup, self.alpha, self.alarm, self.hold = warmup, alpha, alarm, hold
        self.use_quarantine, self.readmit_ms, self.readmit_hold = quarantine, readmit_ms, readmit_hold
        self.steps_seen = 0
        self.bias: dict = {}       # (source, var) -> constant offset vs consensus
        self.noise: dict = {}      # (source, var) -> measurement sigma (three-cornered hat)
        self.res_sigma: dict = {}  # (quarantined or None, source, var) -> healthy residual spread
        self.ms = {s: 1.0 for s in SOURCE_NAMES}   # EW mean of z^2 (1.0 = healthy)
        self.n_obs = {s: 0 for s in SOURCE_NAMES}
        self.quarantined: set = set()
        self.events: list = []     # {"step", "source", "event", "ms"}
        self._flag, self._flag_run, self._ok_run = None, 0, 0
        self._warm = {v: [] for v in VARS}

    # ---- helpers -------------------------------------------------------------------
    @property
    def calibrated(self) -> bool:
        return bool(self.bias)

    @staticmethod
    def _stack(batch, var):
        """(3, n) array in model space, only applicants seen by all 3 sources."""
        srcs = VAR_SOURCES[var]
        arr = np.stack([to_space(var, batch.readings[s][var]) for s in srcs])
        return arr[:, ~np.isnan(arr).any(axis=0)]

    def _weights(self, v):
        return np.array([1.0 / max(self.noise[(s, v)], 1e-3) ** 2 for s in VAR_SOURCES[v]])

    def _residuals(self, C, v, q):
        """Residual of each of the 3 sources for variable v when `q` is quarantined (None = nobody).
        Without a quarantined source in this variable: against the median of the three.
        With one: each source against the inverse-variance mean of the other ACTIVE sources."""
        srcs = VAR_SOURCES[v]
        if q is None or q not in srcs:
            return C - np.median(C, axis=0)
        w = self._weights(v)
        active = [i for i, s in enumerate(srcs) if s != q]
        R = np.empty_like(C)
        for i in range(3):
            others = [j for j in active if j != i]
            R[i] = C[i] - sum(w[j] * C[j] for j in others) / sum(w[j] for j in others)
        return R

    # ---- commissioning -------------------------------------------------------------
    def _finalize_warmup(self) -> None:
        for v in VARS:
            srcs = VAR_SOURCES[v]
            A = np.concatenate(self._warm[v], axis=1)            # 3 x N
            bias = A - A.mean(axis=0)                            # offset of each source vs the mean
            d01, d02, d12 = A[0] - A[1], A[0] - A[2], A[1] - A[2]
            v01, v02, v12 = d01.var(), d02.var(), d12.var()
            var = ((v01 + v02 - v12) / 2, (v01 + v12 - v02) / 2, (v02 + v12 - v01) / 2)
            for i, s in enumerate(srcs):
                self.bias[(s, v)] = float(bias[i].mean())
                self.noise[(s, v)] = float(np.sqrt(max(var[i], 1e-6)))
            C = A - bias.mean(axis=1, keepdims=True)
            for q in (None, *SOURCE_NAMES):
                R = self._residuals(C, v, q)
                for i, s in enumerate(srcs):
                    self.res_sigma[(q, s, v)] = float(max(np.sqrt(np.mean(R[i] ** 2)), 1e-4))
        self._warm = {v: [] for v in VARS}

    # ---- operation -----------------------------------------------------------------
    def observe(self, batch) -> None:
        """Feed one step of readings. Uses no labels."""
        self.steps_seen += 1
        if not self.calibrated:
            for v in VARS:
                self._warm[v].append(self._stack(batch, v))
            if self.steps_seen >= self.warmup:
                self._finalize_warmup()
            return

        q = next(iter(self.quarantined), None)
        zsq = {s: 0.0 for s in SOURCE_NAMES}
        cnt = {s: 0 for s in SOURCE_NAMES}
        for v in VARS:
            A = self._stack(batch, v)
            if A.shape[1] == 0:
                continue
            srcs = VAR_SOURCES[v]
            C = np.stack([A[i] - self.bias[(s, v)] for i, s in enumerate(srcs)])
            R = self._residuals(C, v, q)
            for i, s in enumerate(srcs):
                z = R[i] / self.res_sigma[(q, s, v)]
                zsq[s] += float(np.sum(z ** 2))
                cnt[s] += z.size
        for s in SOURCE_NAMES:
            if cnt[s]:          # nothing comparable this step: hold the last state
                self.ms[s] = (1 - self.alpha) * self.ms[s] + self.alpha * zsq[s] / cnt[s]
                self.n_obs[s] += cnt[s]
        if self.use_quarantine:
            self._update_states()

    def _log(self, source, event):
        self.events.append({"step": self.steps_seen - 1, "source": source, "event": event,
                            "ms": round(self.ms[source], 2)})

    def _update_states(self) -> None:
        if not self.quarantined:
            worst = max(self.ms, key=self.ms.get)
            if self.ms[worst] >= self.alarm:
                self._flag_run = self._flag_run + 1 if worst == self._flag else 1
                self._flag = worst
            else:
                self._flag, self._flag_run = None, 0
            if self._flag_run >= self.hold:
                self.quarantined.add(worst)
                self._log(worst, "quarantined")
                for s in SOURCE_NAMES:          # evidence collected with the bad source inside the
                    if s != worst:              # consensus is contaminated: start the others clean
                        self.ms[s] = 1.0
                self._flag, self._flag_run, self._ok_run = None, 0, 0
        else:
            q = next(iter(self.quarantined))
            self._ok_run = self._ok_run + 1 if self.ms[q] < self.readmit_ms else 0
            if self._ok_run >= self.readmit_hold:
                self.quarantined.clear()
                self.ms[q] = 1.0
                self._log(q, "readmitted")
                self._ok_run = 0

    # ---- outputs -------------------------------------------------------------------
    def trust(self, source: str) -> float:
        """1.0 = behaves like at commissioning; falls toward 0 as it departs from consensus."""
        return float(1.0 / max(1.0, self.ms[source]))

    def precision(self, source: str, var: str) -> float:
        """Inverse-variance fusion weight scaled by trust; 0 while the source is quarantined."""
        if source in self.quarantined:
            return 0.0
        return self.trust(source) / self.noise[(source, var)] ** 2

    def correct(self, source: str, var: str, x):
        """Remove the source's known constant bias (in model space)."""
        return to_space(var, x) - self.bias[(source, var)]

    def culprit(self):
        """The quarantined source, or (soft mode) the source above the alarm level, else None."""
        if not self.calibrated:
            return None
        if self.quarantined:
            return next(iter(self.quarantined))
        s = max(self.ms, key=self.ms.get)
        return s if self.ms[s] >= self.alarm else None

    def status(self) -> dict:
        out = {}
        for s in SOURCE_NAMES:
            if not self.calibrated:
                state = "calibrating"
            elif s in self.quarantined:
                state = "quarantined"
            elif self.ms[s] >= self.alarm:
                state = "degraded"
            else:
                state = "healthy"
            out[s] = {"trust": round(self.trust(s), 3), "ms": round(self.ms[s], 2), "state": state}
        return out
