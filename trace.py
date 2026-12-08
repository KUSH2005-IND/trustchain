"""trace.py - evidence graph, counterfactuals, VOI-lite, and hash-chained audit log."""
import json
import hashlib
import numpy as np

from sim import SOURCE_NAMES, VARS

INCOME_TOLERANCE = 0.15  # 15% difference in income triggers a conflict flag

def build_evidence_graph(readings: dict, fused: dict, decision: str, prob: float) -> dict:
    nodes = [{"id": "decision", "label": f"Decision: {decision}\np={prob:.3f}", "color": "#2ecc71" if decision == "approve" else "#e74c3c"}]
    edges, conflicts = [], []
    inc_vals = []
    fused_inc = np.exp(fused["income"]) if not np.isnan(fused["income"]) else 0
    
    for s in SOURCE_NAMES:
        if "income" in readings.get(s, {}):
            val = readings[s]["income"]
            if not np.isnan(val):
                inc_vals.append((s, val))
                nodes.append({"id": s, "label": f"{s}\n{val:.1f}", "color": "#3498db"})
                if abs(val - fused_inc) / max(fused_inc, 1) > INCOME_TOLERANCE:
                    edges.append({"from": s, "to": "decision", "label": "contradicts", "color": "red"})
                    conflicts.append(f"{s} deviates >{INCOME_TOLERANCE*100:.0f}% from fused")
                else:
                    edges.append({"from": s, "to": "decision", "label": "supports", "color": "green"})
                    
    for i in range(len(inc_vals)):
        for j in range(i + 1, len(inc_vals)):
            s1, v1 = inc_vals[i]
            s2, v2 = inc_vals[j]
            if abs(v1 - v2) / max((v1 + v2)/2, 1) > INCOME_TOLERANCE:
                conflicts.append(f"Conflict: {s1} ({v1:.1f}) vs {s2} ({v2:.1f})")
                edges.append({"from": s1, "to": s2, "label": "conflict", "color": "orange", "dashes": True})
                
    return {"nodes": nodes, "edges": edges, "conflicts": conflicts}

def counterfactual_flip(model, current_features: list, target_class: int) -> dict:
    """Closed-form minimum change in a single feature to flip the decision (cross logit=0)."""
    coef, intercept = model.coef_[0], model.intercept_[0]
    current_logit = intercept + np.dot(coef, current_features)
    delta_logit = 0.0 - current_logit  # Target logit for p=0.5
    
    flips = []
    feature_names = ["income", "debt_ratio", "history_years"]
    for i, name in enumerate(feature_names):
        if coef[i] != 0:
            delta_x = delta_logit / coef[i]
            flips.append({"feature": name, "current": float(current_features[i]), 
                          "required_change": float(delta_x), "new_value": float(current_features[i] + delta_x),
                          "direction": "increase" if delta_x > 0 else "decrease"})
    flips.sort(key=lambda x: abs(x["required_change"]))
    return {"target_class": "approve" if target_class == 0 else "decline", "flips": flips}

def voi_lite(readings: dict, fused: dict, missing: list, engine, current_decision: str) -> list:
    """Impute missing/distrusted sources at low/high plausible values and check if decision flips."""
    voi_list = []
    bounds = {"income": (20.0, 80.0), "debt_ratio": (0.1, 0.6), "history_years": (2.0, 15.0)}
    
    for v in missing:
        low, high = bounds.get(v, (0, 1))
        # Test low
        test_low = fused.copy()
        test_low[v] = np.log(low) if v == "income" else low
        inc_l = np.exp(test_low["income"]) if not np.isnan(test_low["income"]) else 45.0
        prob_l = engine.calibrator.predict_proba([[inc_l, test_low.get("debt_ratio", 0.29), test_low.get("history_years", 7.5)]])[0, 1]
        dec_l = "approve" if prob_l < engine.approve_threshold else "decline"
        
        # Test high
        test_high = fused.copy()
        test_high[v] = np.log(high) if v == "income" else high
        inc_h = np.exp(test_high["income"]) if not np.isnan(test_high["income"]) else 45.0
        prob_h = engine.calibrator.predict_proba([[inc_h, test_high.get("debt_ratio", 0.29), test_high.get("history_years", 7.5)]])[0, 1]
        dec_h = "approve" if prob_h < engine.approve_threshold else "decline"
        
        voi_list.append({"variable": v, "impute_low": low, "impute_high": high, 
                         "prob_low": float(prob_l), "prob_high": float(prob_h),
                         "decision_flips": (dec_l != current_decision) or (dec_h != current_decision),
                         "impact_score": abs(prob_h - prob_l)})
    return sorted(voi_list, key=lambda x: x["impact_score"], reverse=True)

class AuditChain:
    def __init__(self):
        self.records = []
        self.last_hash = "0" * 64
        
    def add_record(self, record: dict) -> str:
        record["prev_hash"] = self.last_hash
        record.pop("hash", None)
        json_str = json.dumps(record, sort_keys=True, separators=(',', ':'))
        record_hash = hashlib.sha256(json_str.encode('utf-8')).hexdigest()
        record["hash"] = record_hash
        self.records.append(record)
        self.last_hash = record_hash
        return record_hash
        
    def verify(self) -> tuple:
        current_hash = "0" * 64
        for i, record in enumerate(self.records):
            temp = record.copy()
            stored_hash = temp.pop("hash")
            temp["prev_hash"] = current_hash
            json_str = json.dumps(temp, sort_keys=True, separators=(',', ':'))
            if hashlib.sha256(json_str.encode('utf-8')).hexdigest() != stored_hash:
                return False, i
            current_hash = stored_hash
        return True, -1

    def tamper(self, index: int, field: str, new_value):
        if 0 <= index < len(self.records):
            self.records[index][field] = new_value  # Hash is NOT updated, breaking the chain

def build_trace(app_id: str, step: int, readings: dict, fused: dict, missing: list, 
                dec_result: dict, engine, chain: AuditChain) -> dict:
    prob = dec_result["confidence"]
    graph = build_evidence_graph(readings, fused, dec_result["decision"], prob)
    
    inc = np.exp(fused["income"]) if not np.isnan(fused["income"]) else 45.0
    debt = fused["debt_ratio"] if not np.isnan(fused["debt_ratio"]) else 0.29
    hist = fused["history_years"] if not np.isnan(fused["history_years"]) else 7.5
    
    trace = {
        "applicant_id": app_id, "step": step,
        "evidence": {s: {v: float(readings[s][v]) if not np.isnan(readings[s][v]) else None for v in readings[s]} for s in readings},
        "provenance": {"fused_values": {k: float(v) if not np.isnan(v) else None for k, v in fused.items()}},
        "conflicts": graph["conflicts"], "confidence": float(prob), "missing": missing,
        "policy_checks": {"min_income": float(np.exp(fused["income"])) >= engine.min_income if not np.isnan(fused["income"]) else False},
        "decision": dec_result["decision"], "reason": dec_result["reason"],
        "counterfactual_flip": counterfactual_flip(engine.model, [inc, debt, hist], 0 if dec_result["decision"]=="approve" else 1),
        "value_of_information": voi_lite(readings, fused, missing, engine, dec_result["decision"]),
        "outcome": None
    }
    chain.add_record(trace)
    return trace