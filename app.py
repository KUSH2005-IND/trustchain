"""app.py - FastAPI backend and dashboard for the TrustChain demo.

Run:  python app.py   then open http://127.0.0.1:8000

What the demo shows
  * every applicant is decided by an adaptive engine (trust-weighted) AND a static twin
    (equal weights), both on the same evidence
  * decisions are made at decision time, stored, and scored only when the outcome arrives
    (OUTCOME_DELAY steps later); costs and calibration are therefore honest, live numbers
  * Inject drift makes the bank source silently optimistic; watch its trust fall
  * each decision has a machine-readable trace, hash-chained in AuditChain; outcomes are
    appended to the chain as their own records
"""
import copy
import itertools
import io
import sys

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel

from engine import DecisionEngine, OutcomeRecalibrator, calc_ece, decision_cost, readings_at
from feedback import FeedbackLoop
from sim import SOURCE_NAMES, SOURCE_VARS, VARS, Simulator
from trace import AuditChain
from trust import TrustTracker

WARMUP, BATCH, OUTCOME_DELAY, SEED = 20, 25, 5, 42
CONFLICT_SIGMA = 3.5      # two sources disagree by more than this many combined noise sigmas
app = FastAPI(title="TrustChain")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")   # Chart.js 4.4.1 and vis-network 9.1.9, served locally: the demo works offline


# ----------------------------------------------------------------------------- helpers
def py(x):
    """Plain-Python copy of x: numpy scalars become numbers, NaN/inf become None."""
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [py(v) for v in x]
    if isinstance(x, np.ndarray):
        return py(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def _space(var, x):
    return float(np.log(x)) if var == "income" else float(x)


def find_conflicts(readings, tracker, tol=CONFLICT_SIGMA):
    """Pairs of sources whose bias-corrected readings disagree by more than their noise explains."""
    bias, noise = getattr(tracker, "bias", {}), getattr(tracker, "noise", {})
    out = []
    for v in VARS:
        srcs = [s for s in SOURCE_NAMES if v in readings[s] and not np.isnan(readings[s][v])]
        val = {s: _space(v, readings[s][v]) - bias.get((s, v), 0.0) for s in srcs}
        for a, b in itertools.combinations(srcs, 2):
            sig = float(np.hypot(noise.get((a, v), np.nan), noise.get((b, v), np.nan)))
            if np.isfinite(sig) and sig > 0 and abs(val[a] - val[b]) / sig > tol:
                out.append({"var": v, "a": a, "b": b, "z": round(abs(val[a] - val[b]) / sig, 1)})
    return out


def trust_colour(t, present=True):
    if not present:
        return {"background": "#ecf0f1", "border": "#95a5a6"}
    if t > 0.7:
        return {"background": "#d5f5e3", "border": "#27ae60"}
    if t > 1 / 3:
        return {"background": "#fdebd0", "border": "#e67e22"}
    return {"background": "#fadbd8", "border": "#c0392b"}


# ----------------------------------------------------------------------------- state
class State:
    def __init__(self, seed=SEED):
        self.sim = Simulator(seed=seed, n_steps=1000, batch_size=BATCH, outcome_delay=OUTCOME_DELAY)
        self.tracker = TrustTracker(warmup=WARMUP)
        self.feedback = FeedbackLoop()
        self.chain = AuditChain()
        batches = [self.sim.batch(i) for i in range(WARMUP)]
        truths = [self.sim.truth(i) for i in range(WARMUP)]
        for b in batches:                       # commissioning on clean data
            self.tracker.observe(b)
        self.adaptive = DecisionEngine(self.tracker, is_static=False,
                                       recal=OutcomeRecalibrator(min_n=150, window=450, refit_every=25))
        self.static = DecisionEngine(self.tracker, is_static=True)
        real, sys.stdout = sys.stdout, io.StringIO()
        try:
            self.adaptive.train(batches, truths)
            self.static.train(batches, truths)
        finally:
            sys.stdout = real
        self.step = WARMUP - 1                  # last processed step
        self.pending = {}                       # step -> (adaptive decisions, static decisions)
        self.history = []                       # one table row per step
        self.traces = {}                        # applicant id -> trace (outcome filled in later)
        self.cost = {"adaptive": 0.0, "static": 0.0, "n": 0}
        self.live = {"adaptive": ([], []), "static": ([], []), "raw": ([], [])}   # (p_default, outcome) of scored cases
        self.drifts = []
        self.shifts = []
        self.n_events_sent = 0                  # tracker.events already reported to the UI
        self.rec0_decision = None               # decision stored in chain record 0


state = State()


# ----------------------------------------------------------------------------- one step
def evidence_of(readings, shares, tracker):
    ev = {}
    for v in VARS:
        rows = []
        for s in SOURCE_NAMES:
            if v not in SOURCE_VARS[s]:
                continue
            x = readings[s][v]
            rows.append({"source": s, "status": "missing" if np.isnan(x) else "observed",
                         "value": None if np.isnan(x) else float(x),
                         "trust": round(tracker.trust(s), 3),
                         "weight_share": round(shares.get(v, {}).get(s, 0.0), 3)})
        ev[v] = rows
    return ev


def make_trace(st, i, app_id, readings, d, ds, conflicts):
    fused = d["fused"]
    inc = fused["income"]
    return {
        "step": i, "id": app_id, "decision": d["decision"],
        "confidence": d["confidence"], "culprit": None,
        "basis": d["basis"], "reason": d["reason"],
        "provenance": f"synthetic simulator, seed {SEED}, step {i}; sources: {', '.join(SOURCE_NAMES)}",
        "evidence": evidence_of(readings, d["shares"], st.tracker),
        "fused": fused, "missing": d["missing"], "imputed_with_prior": d["imputed"],
        "conflicts": conflicts,
        "uncertainty": {"p_default": d["p_default"], "p_raw_before_outcome_feedback": d.get("p_raw"), "p_decision_correct": d["confidence"],
                        "review_band": list(st.adaptive.abstain_band),
                        "approve_threshold": st.adaptive.approve_threshold},
        "policy_checks": [{"rule": "minimum income", "threshold": st.adaptive.min_income,
                           "value": None if inc is None or not np.isfinite(inc) else inc,
                           "passed": bool(np.isfinite(inc) and inc >= st.adaptive.min_income)}],
        "source_health": {s: {"trust": round(st.tracker.trust(s), 3),
                              "state": st.tracker.status()[s]["state"]} for s in SOURCE_NAMES},
        "excluded_sources": list(d.get("excluded", [])),
        "static_twin_decision": ds["decision"],
        "outcome": None,
    }


def build_graph(st, readings, d, conflicts):
    fused = d["fused"]
    bad = {(c["var"], c["a"]) for c in conflicts} | {(c["var"], c["b"]) for c in conflicts}
    nodes, edges = [], []
    for s in SOURCE_NAMES:
        present = not np.isnan(readings[s][SOURCE_VARS[s][0]])
        t = st.tracker.trust(s)
        nodes.append({"id": f"s_{s}", "level": 0, "shape": "box", "color": trust_colour(t, present),
                      "label": f"{s}\ntrust {t:.2f}" + ("" if present else "\nMISSING")})
    for v in VARS:
        val = fused[v]
        nodes.append({"id": f"v_{v}", "level": 1, "shape": "ellipse",
                      "color": {"background": "#d6eaf8", "border": "#2e86c1"},
                      "label": f"{v}\n" + ("n/a" if not np.isfinite(val) else f"{val:.2f}")})
    nodes.append({"id": "decision", "level": 2, "shape": "box", "borderWidth": 3,
                  "color": {"background": {"approve": "#abebc6", "decline": "#f5b7b1", "abstain": "#f9e79f"}[d["decision"]],
                            "border": "#34495e"},
                  "label": f"{d['decision'].upper()}\n{d['basis']}"})
    for v in VARS:
        for s in SOURCE_NAMES:
            if v not in SOURCE_VARS[s] or np.isnan(readings[s][v]):
                continue
            share = d["shares"].get(v, {}).get(s, 0.0)
            e = {"from": f"s_{s}", "to": f"v_{v}", "label": f"{readings[s][v]:.2f}",
                 "width": 1 + 4 * share, "font": {"size": 10}}
            if (v, s) in bad:
                e.update(color={"color": "#c0392b"}, dashes=True)
            edges.append(e)
        edges.append({"from": f"v_{v}", "to": "decision", "color": {"color": "#aab7b8"}})
    return {"nodes": nodes, "edges": edges}


RECENT = 300     # scoreboard calibration is over the last RECENT scored cases, so a change shows up quickly


def recent_ece(pair):
    p, y = pair[0][-RECENT:], pair[1][-RECENT:]
    return calc_ece(y, p) if len(y) >= 100 else None


def recent_bias(pair):
    p, y = pair[0][-RECENT:], pair[1][-RECENT:]
    return float(np.mean(p) - np.mean(y)) if len(y) >= 100 else None


def process_step(st):
    st.step += 1
    i = st.step
    batch = st.sim.batch(i)
    st.tracker.observe(batch)
    n = len(batch.ids)
    rd = [readings_at(batch, j) for j in range(n)]
    da = [st.adaptive.decide(r) for r in rd]
    ds = [st.static.decide(r) for r in rd]
    st.pending[i] = (da, ds, rd)
    confl = [find_conflicts(r, st.tracker) for r in rd]

    # Outcomes that arrive now belong to the batch decided OUTCOME_DELAY steps ago.
    src = i - st.sim.outcome_delay
    rev = st.sim.revealed(i)
    if rev is not None and src in st.pending:
        ids, outcomes = rev
        da0, ds0, rd0 = st.pending.pop(src)
        for aid, a, s, o in zip(ids, da0, ds0, outcomes):
            o = int(o)
            st.cost["adaptive"] += decision_cost(a["decision"], o)
            st.cost["static"] += decision_cost(s["decision"], o)
            st.cost["n"] += 1
            for key, dec in (("adaptive", a), ("static", s)):
                if dec["p_default"] is not None:
                    st.live[key][0].append(dec["p_default"]); st.live[key][1].append(o)
            if a.get("p_raw") is not None:                      # the same decisions, before outcome feedback
                st.live["raw"][0].append(a["p_raw"]); st.live["raw"][1].append(o)
            tr = st.traces.get(str(int(aid)))
            if tr is not None:
                tr["outcome"] = {"step": i, "defaulted": bool(o), "decision_was_correct":
                                 None if a["decision"] == "abstain" else bool((a["decision"] == "decline") == bool(o))}
            st.chain.add_record(py({"type": "outcome", "step": i, "id": int(aid), "decision": a["decision"],
                                    "predicted_p_default": a["p_default"], "defaulted": bool(o)}))
        st.adaptive.learn_from_outcomes(da0, outcomes)           # outcomes that arrived now update future confidence
        st.feedback.update_batch(st.adaptive, rd0, outcomes, i)   # ...and judge each source by what happened
    culprit = st.feedback.get_culprit()

    # One decision record per applicant goes into the hash chain.
    for j in range(n):
        aid = str(int(batch.ids[j]))
        tr = py(make_trace(st, i, aid, rd[j], da[j], ds[j], confl[j]))
        tr["culprit"] = culprit
        st.traces[aid] = copy.deepcopy(tr)
        if not st.chain.records:
            st.rec0_decision = tr["decision"]
        st.chain.add_record(tr)

    # The applicant shown in the UI: a model decision with a conflict, else any conflict, else an abstain, else the first.
    pick = lambda cond: next((k for k in range(n) if cond(k)), None)
    j = next((x for x in (pick(lambda k: confl[k] and da[k]["basis"] == "model"), pick(lambda k: confl[k]),
                          pick(lambda k: da[k]["decision"] == "abstain")) if x is not None), 0)
    d, s_d = da[j], ds[j]
    aid = int(batch.ids[j])
    shown = {
        "id": aid, "decision": d["decision"], "basis": d["basis"], "reason": d["reason"],
        "confidence": d["confidence"], "p_default": d["p_default"],
        "static_decision": s_d["decision"], "conflicts": confl[j], "missing": d["missing"],
        "fused": d["fused"],
        "contribs": st.adaptive.contributions(d["fused"]) if d["basis"] == "model" else [],
        "counterfactual": st.adaptive.counterfactual(d["fused"]) if d["basis"] == "model" else [],
    }
    row = {"step": i, "id": aid, "decision": d["decision"], "p_default": d["p_default"],
           "conflicts": len(confl[j]), "static": s_d["decision"], "culprit": culprit}
    st.history.append(row)

    new_events = st.tracker.events[st.n_events_sent:]
    st.n_events_sent = len(st.tracker.events)
    counts = {k: sum(x["decision"] == k for x in da) for k in ("approve", "decline", "abstain")}
    n_scored = st.cost["n"]
    lp = lambda k: st.live[k]
    return py({
        "step": i, "decision": shown, "row": row,
        "graph": build_graph(st, rd[j], d, confl[j]),
        "trust": {s: st.tracker.trust(s) for s in SOURCE_NAMES},
        "blame": st.feedback.blame_ewma,                        # mean harm per source, nats per applicant
        "outcome_check": {s: {"harm": round(v["harm"], 4), "z": None if not np.isfinite(v["se"]) or v["se"] == 0 else round(v["harm"] / v["se"], 1),
                              "n": v["n"], "confirmed": v["confirmed"]} for s, v in st.feedback.stats().items()},
        "status": st.tracker.status(),
        "alarm": st.tracker.culprit(),
        "events": new_events,
        "culprit": culprit,
        "batch": {**counts, "conflicts": sum(1 for c in confl if c),
                  "differs_from_static": sum(a["decision"] != b["decision"] for a, b in zip(da, ds))},
        "scoreboard": {
            "scored": n_scored,
            "cost_adaptive": st.cost["adaptive"] / n_scored if n_scored else None,
            "cost_static": st.cost["static"] / n_scored if n_scored else None,
            "ece_adaptive": recent_ece(lp("adaptive")), "ece_static": recent_ece(lp("static")),
            "ece_raw": recent_ece(lp("raw")),
            "bias_adaptive": recent_bias(lp("adaptive")), "bias_raw": recent_bias(lp("raw")),
            "recal_fits": st.adaptive.recal.n_fits if st.adaptive.recal else 0,
        },
        "drifts": st.drifts, "chain_records": len(st.chain.records),
    })


# ----------------------------------------------------------------------------- API
class DriftReq(BaseModel):
    source: str = "bank"
    magnitude: float = 0.8


class AppetiteReq(BaseModel):
    threshold: float = 0.25


@app.get("/", response_class=HTMLResponse)
async def read_root():
    return HTML_PAGE


@app.post("/step")
async def run_step():
    return process_step(state)


@app.post("/drift")
async def inject_drift(req: DriftReq = DriftReq()):
    """Silent drift from the next step on: the source keeps returning plausible values."""
    if req.source not in SOURCE_NAMES:
        raise HTTPException(400, f"source must be one of {SOURCE_NAMES}")
    d = state.sim.add_drift(req.source, start=None, magnitude=req.magnitude, ramp=10)
    state.drifts.append({"source": d.source, "start": d.start, "magnitude": d.magnitude})
    return {"status": f"{req.source} drifts from step {d.start}", "start": d.start}


@app.post("/repair")
async def repair(req: DriftReq = DriftReq()):
    """The source is fixed from the next step on. Trust is NOT reset: the tracker must earn it back."""
    n = state.sim.end_faults(req.source)
    return {"status": f"{req.source} repaired from step {state.step + 1}" if n else "no active fault", "start": state.step + 1}


@app.post("/shift")
async def shift_world():
    """The world gets riskier from the next step on (default-model intercept +0.8). No source can see it."""
    start = state.step + 1
    state.sim.shift_at, state.sim.shift_delta = start, 0.8
    state.shifts.append({"start": start, "delta": 0.8})
    return {"status": f"the world gets riskier from step {start}", "start": start}


@app.post("/appetite")
async def set_appetite(req: AppetiteReq):
    state.adaptive.set_appetite(req.threshold)
    state.static.set_appetite(req.threshold)
    return {"threshold": state.adaptive.approve_threshold, "band": state.adaptive.abstain_band}


@app.post("/tamper")
async def tamper_log():
    """Flip the decision stored in record 0, so the change is never a no-op."""
    if not state.chain.records:
        return {"status": "nothing to tamper with yet"}
    old = state.rec0_decision
    new = "decline" if old == "approve" else "approve"
    state.chain.tamper(0, "decision", new)
    return {"status": f"record 0: decision {old} -> {new}"}


@app.get("/verify")
async def verify_chain():
    valid, idx = state.chain.verify()
    return {"valid": bool(valid), "broken_index": idx, "records": len(state.chain.records)}


@app.get("/trace/{app_id}")
async def get_trace(app_id: str):
    tr = state.traces.get(app_id)
    if tr is None:
        raise HTTPException(404, "no trace for that applicant")
    return py(tr)


@app.post("/reset")
async def reset():
    global state
    state = State()
    return {"status": "reset"}


# ----------------------------------------------------------------------------- page
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrustChain</title>
<script src="/static/chart.umd.js"></script>
<script src="/static/vis-network.min.js"></script>
<style>
:root{--bg:#f4f6f9;--card:#fff;--ink:#1f2d3a;--mute:#6b7a89;--line:#e1e6ec;--ok:#1e8449;--warn:#b9770e;--bad:#c0392b;--blue:#2471a3}
*{box-sizing:border-box}
body{font-family:'Segoe UI',system-ui,sans-serif;margin:0;padding:16px 20px;background:var(--bg);color:var(--ink)}
h1{margin:0 0 2px;font-size:22px}.sub{color:var(--mute);font-size:13px;margin-bottom:12px}
h2{margin:0 0 10px;font-size:15px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
button{padding:8px 14px;border:0;border-radius:6px;cursor:pointer;font-weight:600;color:#fff;background:var(--blue)}
button.drift{background:var(--bad)}button.tamper{background:#d68910}button.verify{background:var(--ok)}
button.plain{background:#7f8c8d}button.on{background:#117a65}
.slider{display:flex;align-items:center;gap:8px;font-size:13px;background:var(--card);padding:6px 10px;border-radius:6px;border:1px solid var(--line)}
.banner{padding:9px 12px;border-radius:6px;margin:6px 0;font-size:14px;border:1px solid transparent}
.ok{background:#d5f5e3;color:#145a32;border-color:#abebc6}.fail{background:#fadbd8;color:#78281f;border-color:#f5b7b1}.note{background:#fef9e7;color:#7d6608;border-color:#f9e79f}
.grid{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;margin-top:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;min-width:0}
.pill{display:inline-block;padding:3px 10px;border-radius:12px;font-weight:700;font-size:13px;color:#fff}
.approve{background:var(--ok)}.decline{background:var(--bad)}.abstain{background:#b7950b}
.kv{display:flex;flex-wrap:wrap;gap:6px 18px;margin:8px 0;font-size:14px}.kv span{color:var(--mute)}
ul{margin:4px 0 8px 18px;padding:0;font-size:13px}li{margin:2px 0}
#graph{height:300px;border:1px solid var(--line);border-radius:6px}
.score{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:8px}
.stat{background:#f8f9fa;border:1px solid var(--line);border-radius:6px;padding:8px}.stat b{display:block;font-size:19px}.stat small{color:var(--mute)}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}
tbody tr{cursor:pointer}tbody tr:hover{background:#f2f6fa}
pre{background:#0f1b26;color:#d6e4f0;padding:12px;border-radius:6px;max-height:340px;overflow:auto;font-size:12px}
canvas{max-width:100%}
@media (max-width:900px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<h1>TrustChain</h1>
<div class="sub">Self-auditing decisions on synthetic loan data: every decision has evidence, uncertainty, conflicts, a hash-chained trace, and an outcome that feeds back into source trust.</div>

<div class="bar">
  <button id="btnStep" onclick="step()">Next step</button>
  <button id="btnAuto" class="plain" onclick="toggleAuto()">Auto-run</button>
  <button class="drift" onclick="injectDrift()">Inject drift (bank, +0.8)</button>
  <label class="slider">Risk appetite: decline above p(default)
    <input id="appetite" type="range" min="0.10" max="0.50" step="0.01" value="0.25" oninput="appetiteLabel()" onchange="setAppetite()">
    <b id="appetiteVal">0.25</b></label>
  <button class="plain" onclick="repairBank()">Repair bank</button>
  <button class="drift" onclick="shiftWorld()">World gets riskier</button>
  <button class="tamper" onclick="tamper()">Tamper with log</button>
  <button class="verify" onclick="verify()">Verify chain</button>
  <button class="plain" onclick="resetAll()">Reset</button>
</div>
<div id="chain" class="banner ok">Chain: no records yet</div>
<div id="alarm" class="banner ok">Sources: calibrating</div>

<div class="grid">
  <div class="card">
    <h2>Latest decision and evidence</h2>
    <div id="decision">Press <b>Next step</b> or <b>Auto-run</b>.</div>
    <div id="graph"></div>
  </div>
  <div class="card">
    <h2>Live scoreboard (decided at decision time, scored when the outcome arrives)</h2>
    <div class="score">
      <div class="stat"><small>Cost per applicant, adaptive</small><b id="cA">-</b></div>
      <div class="stat"><small>Cost per applicant, static</small><b id="cS">-</b></div>
      <div class="stat"><small>Outcomes scored</small><b id="nScored">0</b></div>
      <div class="stat"><small>Recent ECE, with outcome feedback</small><b id="eA">-</b></div>
      <div class="stat"><small>Recent ECE, same model without feedback</small><b id="eR">-</b></div>
      <div class="stat"><small>Recent ECE, static twin</small><b id="eS">-</b></div>
      <div class="stat"><small>This batch: differs from static</small><b id="diff">-</b></div>
    </div>
    <canvas id="costChart" height="110"></canvas>
  </div>
  <div class="card"><h2>Source trust (label-free, from cross-source agreement)</h2><canvas id="trustChart" height="130"></canvas></div>
  <div class="card"><h2>Outcome-based harm per source (log-loss with minus without it; above 0 = hurts)</h2><canvas id="blameChart" height="130"></canvas></div>
</div>

<div class="grid">
  <div class="card">
    <h2>Decision history (click a row for its trace)</h2>
    <table id="hist"><thead><tr><th>Step</th><th>ID</th><th>Decision</th><th>p(default)</th><th>Conflicts</th><th>Static says</th><th>Culprit</th></tr></thead><tbody></tbody></table>
  </div>
  <div class="card"><h2>Machine-readable trace</h2><pre id="trace">Select a row.</pre></div>
</div>

<script>
const SRC = ['declared','bank','bureau','employer'];
const COL = {declared:'#2471a3',bank:'#8e44ad',bureau:'#17a589',employer:'#d68910'};
let lastEvent = '', driftStep = null, timer = null, busy = false, network = null;

const driftLine = {id:'driftLine', afterDraw(chart){
  if (driftStep === null) return;
  const idx = chart.data.labels.indexOf(driftStep); if (idx < 0) return;
  const x = chart.scales.x.getPixelForValue(idx), a = chart.chartArea, c = chart.ctx;
  c.save(); c.strokeStyle = '#c0392b'; c.setLineDash([5,4]); c.beginPath(); c.moveTo(x,a.top); c.lineTo(x,a.bottom); c.stroke(); c.restore();
}};
function mk(id, datasets, ymax){
  return new Chart(document.getElementById(id), {type:'line', plugins:[driftLine],
    data:{labels:[], datasets}, options:{animation:false, responsive:true, interaction:{mode:'index', intersect:false},
      elements:{point:{radius:0}, line:{tension:0.25, borderWidth:2}}, scales:{y:{min:0, max:ymax}}}});
}
const lines = () => SRC.map(s => ({label:s, data:[], borderColor:COL[s], fill:false}));
const trustChart = mk('trustChart', lines(), 1.05);
const blameChart = mk('blameChart', lines(), undefined); blameChart.options.scales.y.min = undefined;
const costChart = mk('costChart', [{label:'adaptive', data:[], borderColor:'#2471a3'}, {label:'static', data:[], borderColor:'#c0392b', borderDash:[6,4]}], undefined);

const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f = (x, k=3) => (x === null || x === undefined) ? '-' : Number(x).toFixed(k);

function renderDecision(d){
  const same = d.static_decision === d.decision;
  const conf = d.conflicts.length ? '<ul>' + d.conflicts.map(c => `<li>${esc(c.var)}: <b>${esc(c.a)}</b> vs <b>${esc(c.b)}</b> disagree by ${c.z} sigma</li>`).join('') + '</ul>' : 'none';
  const miss = d.missing.length ? esc(d.missing.join(', ')) : 'none';
  const contrib = d.contribs.length ? '<ul>' + d.contribs.map(c => `<li>${esc(c.feature)} = ${f(c.value,2)} pushes risk ${c.effect > 0 ? 'up' : 'down'} (${f(c.effect,2)} logit)</li>`).join('') + '</ul>' : '';
  const cf = d.counterfactual.length ? '<ul>' + d.counterfactual.map(c => `<li>would flip if ${esc(c.feature)} were ${f(c.flip_at,2)} (now ${f(c.current,2)})</li>`).join('') + '</ul>' : '';
  document.getElementById('decision').innerHTML = `
    <div>Applicant <b>${d.id}</b> <span class="pill ${d.decision}">${d.decision.toUpperCase()}</span>
      <span style="color:var(--mute)">(${esc(d.basis)})</span></div>
    <div class="kv"><div><span>confidence in decision</span> ${f(d.confidence)}</div><div><span>p(default)</span> ${f(d.p_default)}</div>
      <div><span>static twin says</span> <b style="color:${same ? 'inherit' : 'var(--bad)'}">${esc(d.static_decision)}</b></div></div>
    <div style="font-size:13px;color:var(--mute)">${esc(d.reason)}</div>
    <div class="kv"><div><span>conflicts</span> ${conf}</div><div><span>missing variables</span> ${miss}</div></div>
    ${contrib ? '<div><span style="color:var(--mute);font-size:13px">why</span>' + contrib + '</div>' : ''}
    ${cf ? '<div><span style="color:var(--mute);font-size:13px">smallest change that flips it</span>' + cf + '</div>' : ''}`;
}
function renderGraph(g){
  const data = {nodes:new vis.DataSet(g.nodes), edges:new vis.DataSet(g.edges)};
  if (!network) network = new vis.Network(document.getElementById('graph'), data, {
    layout:{hierarchical:{enabled:true, direction:'LR', levelSeparation:170, nodeSpacing:70}},
    physics:false, nodes:{font:{size:13}}, edges:{arrows:{to:{scaleFactor:0.5}}, smooth:{type:'cubicBezier'}}});
  else network.setData(data);
}
function push(chart, label, values){
  chart.data.labels.push(label);
  chart.data.datasets.forEach((ds, k) => ds.data.push(values[k]));
  if (chart.data.labels.length > 120){ chart.data.labels.shift(); chart.data.datasets.forEach(ds => ds.data.shift()); }
  chart.update();
}
function render(r){
  renderDecision(r.decision); renderGraph(r.graph);
  push(trustChart, r.step, SRC.map(s => r.trust[s]));
  push(blameChart, r.step, SRC.map(s => r.blame[s] === undefined ? null : r.blame[s]));
  const sb = r.scoreboard;
  push(costChart, r.step, [sb.cost_adaptive, sb.cost_static]);
  document.getElementById('cA').textContent = f(sb.cost_adaptive); document.getElementById('cS').textContent = f(sb.cost_static);
  document.getElementById('nScored').textContent = sb.scored;
  document.getElementById('eA').textContent = f(sb.ece_adaptive); document.getElementById('eS').textContent = f(sb.ece_static); document.getElementById('eR').textContent = f(sb.ece_raw);
  document.getElementById('diff').textContent = r.batch.differs_from_static + ' / ' + (r.batch.approve + r.batch.decline + r.batch.abstain);
  const al = document.getElementById('alarm');
  const q = SRC.filter(s => r.status[s] && r.status[s].state === 'quarantined');
  const dg = SRC.filter(s => r.status[s] && r.status[s].state === 'degraded');
  (r.events || []).forEach(e => { lastEvent = `step ${e.step}: ${e.source} ${e.event}`; });
  const oc = r.outcome_check || {};
  const conf = q.filter(s => oc[s] && oc[s].confirmed).map(s => `${s} (harm ${f(oc[s].harm,3)} nats/applicant, z=${oc[s].z})`);
  if (q.length){ al.className = 'banner fail'; al.textContent = `Quarantined: ${q.join(', ')}. Its evidence is excluded from every fusion; the remaining sources carry the decisions. It is still watched and is readmitted after sustained agreement.` + (conf.length ? ' Outcomes confirm: ' + conf.join(', ') + '.' : ' Outcomes so far: ' + q.map(s => oc[s] ? `${s} harm ${f(oc[s].harm,3)}, z=${oc[s].z} (confirmed at z>=4)` : s).join('; ') + '.') + (lastEvent ? ' Last event: ' + lastEvent : ''); }
  else if (dg.length){ al.className = 'banner fail'; al.textContent = `Alarm on "${dg.join(', ')}": confirming before quarantine.`; }
  else if (lastEvent && /readmit/i.test(lastEvent)){ al.className = 'banner ok'; al.textContent = 'All sources healthy again. ' + lastEvent; }
  else if (r.culprit){ al.className = 'banner note'; al.textContent = `Outcomes say "${r.culprit}" is hurting decisions (harm ${f(oc[r.culprit].harm,3)} nats/applicant, z=${oc[r.culprit].z}) but trust.py has not flagged it`; }
  else { al.className = 'banner ok'; al.textContent = 'All sources healthy'; }
  document.getElementById('chain').dataset.n = r.chain_records;
  if (document.getElementById('chain').className.includes('ok')) document.getElementById('chain').textContent = `Chain: ${r.chain_records} records, not yet verified`;
  const w = r.row, tb = document.querySelector('#hist tbody');
  tb.insertAdjacentHTML('afterbegin', `<tr onclick="loadTrace(${w.id})"><td>${w.step}</td><td>${w.id}</td><td>${esc(w.decision)}</td><td>${f(w.p_default)}</td><td>${w.conflicts}</td><td>${esc(w.static)}</td><td>${esc(w.culprit || '-')}</td></tr>`);
  while (tb.rows.length > 25) tb.deleteRow(-1);
}

async function step(){
  if (busy) return; busy = true;
  try { const res = await fetch('/step', {method:'POST'}); if (!res.ok) throw new Error(res.status); render(await res.json()); }
  catch (e){ console.error(e); stopAuto(); }
  finally { busy = false; }
}
function stopAuto(){ if (timer){ clearInterval(timer); timer = null; } const b = document.getElementById('btnAuto'); b.textContent = 'Auto-run'; b.className = 'plain'; }
function toggleAuto(){ if (timer){ stopAuto(); return; } timer = setInterval(step, 900); const b = document.getElementById('btnAuto'); b.textContent = 'Pause'; b.className = 'on'; step(); }
async function injectDrift(){
  const res = await fetch('/drift', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({source:'bank', magnitude:0.8})});
  const d = await res.json(); driftStep = d.start;
  const al = document.getElementById('alarm'); al.className = 'banner note'; al.textContent = 'Drift injected: ' + d.status + '. The bank keeps returning plausible values; nothing flags an error.';
}
async function repairBank(){
  const d = await (await fetch('/repair', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({source:'bank'})})).json();
  const al = document.getElementById('alarm'); al.className = 'banner note'; al.textContent = d.status + '. Trust is not reset: the system must see the source agree again before it readmits it.';
}
async function shiftWorld(){
  const d = await (await fetch('/shift', {method:'POST'})).json(); driftStep = d.start;
  const al = document.getElementById('alarm'); al.className = 'banner note';
  al.textContent = 'World shift: ' + d.status + '. No source sees it. Watch the model go over-confident, then outcome feedback correct it as outcomes arrive.';
}
function appetiteLabel(){ document.getElementById('appetiteVal').textContent = document.getElementById('appetite').value; }
async function setAppetite(){ await fetch('/appetite', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({threshold:parseFloat(document.getElementById('appetite').value)})}); }
async function verify(){
  const d = await (await fetch('/verify')).json(), el = document.getElementById('chain');
  if (d.valid){ el.className = 'banner ok'; el.textContent = `Chain verified: ${d.records} records intact`; }
  else { el.className = 'banner fail'; el.textContent = `Chain BROKEN at record ${d.broken_index} (of ${d.records}): the log was altered after it was written`; }
}
async function tamper(){ const d = await (await fetch('/tamper', {method:'POST'})).json(); await verify(); }
async function loadTrace(id){ const res = await fetch('/trace/' + id); document.getElementById('trace').textContent = res.ok ? JSON.stringify(await res.json(), null, 2) : 'no trace'; }
async function resetAll(){
  stopAuto(); await fetch('/reset', {method:'POST'}); driftStep = null; lastEvent = '';
  [trustChart, blameChart, costChart].forEach(c => { c.data.labels = []; c.data.datasets.forEach(d => d.data = []); c.update(); });
  document.querySelector('#hist tbody').innerHTML = ''; document.getElementById('trace').textContent = 'Select a row.';
  document.getElementById('decision').innerHTML = 'Press <b>Next step</b> or <b>Auto-run</b>.';
  document.getElementById('chain').className = 'banner ok'; document.getElementById('chain').textContent = 'Chain: no records yet';
  document.getElementById('alarm').className = 'banner ok'; document.getElementById('alarm').textContent = 'Sources: calibrating';
  ['cA','cS','eA','eS','eR','diff'].forEach(i => document.getElementById(i).textContent = '-'); document.getElementById('nScored').textContent = '0';
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
