"""attribution.py - which source do the OUTCOMES say is hurting decisions?

trust.py judges sources without labels (agreement with the others). This module judges them only by
what happened afterwards, so it is independent evidence.

For every applicant whose outcome has arrived we compute the model's probability twice from the same
readings: (a) with all sources at equal weight, (b) with source s removed. If (a) is the worse
predictor of what really happened, the source hurt:

    harm_s = mean over scored applicants of  logloss(p with s) - logloss(p without s)     (nats per applicant)

harm_s > 0: including s made predictions worse. harm_s < 0: s helped (it carries information).
Equal weights and no quarantine are used on purpose: the question is whether the source's evidence,
taken at face value, agrees with reality, whatever the rest of the system did with it. That also
works for a source that is currently quarantined.
"""
from __future__ import annotations

import numpy as np

from engine import _fuse, _x
from sim import SOURCE_NAMES


def _ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def source_harm(engine, readings_list, outcomes):
    """Per-applicant harm of each source for one batch of arrived outcomes.
    Returns ({source: array of logloss(with) - logloss(without)}, n_applicants_used)."""
    y = np.asarray(outcomes, float)
    full, alts, keep = [], {s: [] for s in SOURCE_NAMES}, []
    for k, r in enumerate(readings_list):
        f_all, _, _ = _fuse(r, engine.trust, "oracle", ())
        if not np.isfinite(f_all["income"]):
            continue
        xs = {}
        for s in SOURCE_NAMES:
            f_s, _, _ = _fuse(r, engine.trust, "oracle", (s,))
            if not np.isfinite(f_s["income"]):          # removing s leaves no income: cannot compare
                xs = None
                break
            xs[s] = _x(f_s)
        if xs is None:
            continue
        keep.append(k); full.append(_x(f_all))
        for s in SOURCE_NAMES:
            alts[s].append(xs[s])
    if not keep:
        return {s: np.zeros(0) for s in SOURCE_NAMES}, 0
    yk = y[keep]
    ll_full = _ll(engine._p(np.array(full)), yk)
    return {s: ll_full - _ll(engine._p(np.array(alts[s])), yk) for s in SOURCE_NAMES}, len(keep)
