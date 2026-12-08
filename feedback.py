"""feedback.py - outcome loop with outcome-based source attribution.

Replaces the earlier version, whose blame was a share of the trust scores (so it only restated the
label-free signal, and kept blaming a source that was already quarantined). Here a source is judged
ONLY by what happened to the applicants it helped decide: see attribution.py.

For each source we keep the per-applicant harm (log-loss with the source minus without it) of the
last `window` scored applicants. A source is a CULPRIT when the mean harm is positive by more than
`z` standard errors: the outcomes say that including it makes predictions worse. The rule is checked
after every batch, so z = 2 gave false alarms in 7 of 10 clean dev runs; z = 4 gave none in 60 dev
runs, at the price of slower and less sensitive confirmation (see attribution_experiment.py).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from attribution import source_harm
from sim import SOURCE_NAMES


class FeedbackLoop:
    def __init__(self, window: int = 600, z: float = 4.0, min_n: int = 200):
        self.window, self.z, self.min_n = window, z, min_n
        self.diffs = {s: deque(maxlen=window) for s in SOURCE_NAMES}
        self.n_updates = 0                     # batches of arrived outcomes processed

    def update_batch(self, engine, readings_list, outcomes, step: int | None = None):
        """Call when the outcomes of an earlier batch arrive. `readings_list` are THAT batch's readings."""
        harm, n = source_harm(engine, readings_list, outcomes)
        for s in SOURCE_NAMES:
            self.diffs[s].extend(harm[s].tolist())
        self.n_updates += 1

    def update(self, *args, **kwargs):
        """Old per-decision interface, kept so existing callers do not break: it does nothing,
        because attribution needs the readings of the batch (use update_batch)."""
        return None

    def stats(self) -> dict:
        out = {}
        for s in SOURCE_NAMES:
            x = np.fromiter(self.diffs[s], float)
            n = len(x)
            mean = float(x.mean()) if n else 0.0
            se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
            out[s] = {"harm": mean, "se": se, "n": n,
                      "confirmed": bool(n >= self.min_n and mean - self.z * se > 0)}
        return out

    @property
    def blame_ewma(self) -> dict:
        """Name kept for the dashboard: mean harm per source (nats per applicant; > 0 = hurts)."""
        return {s: v["harm"] for s, v in self.stats().items()}

    def get_culprit(self, threshold: float | None = None):
        """The source the outcomes confirm as harmful (largest mean harm), else None."""
        hit = {s: v["harm"] for s, v in self.stats().items() if v["confirmed"]}
        return max(hit, key=hit.get) if hit else None

    def status(self) -> dict:
        return {s: round(v["harm"], 4) for s, v in self.stats().items()}
