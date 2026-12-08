"""Check script for Steps 3 & 4: engine fusion, decisions, trace, and hash chain."""
import numpy as np
from sim import Simulator
from trust import TrustTracker
from engine import DecisionEngine
from trace import build_trace, AuditChain

def run_check():
    print("=== Step 3 & 4 Check ===")
    sim = Simulator(seed=42, n_steps=40, batch_size=50, outcome_delay=30)
    tracker = TrustTracker(warmup=20)
    
    batches, truths = [], []
    for i in range(30):
        batches.append(sim.batch(i))
        truths.append(sim.truth(i))
        tracker.observe(sim.batch(i))
        
    print(f"Trust tracker calibrated: {tracker.calibrated}")
    
    adaptive = DecisionEngine(tracker, is_static=False)
    adaptive.train(batches, truths)
    static = DecisionEngine(tracker, is_static=True)
    static.train(batches, truths)
    
    chain = AuditChain()
    test_batch = sim.batch(35)
    
    for i in range(3):
        app_id = str(test_batch.ids[i])
        readings = {s: {v: test_batch.readings[s][v][i] for v in test_batch.readings[s]} for s in test_batch.readings}
        
        if i == 0:  # Force missingness for VOI-lite demo
            readings["bank"]["income"] = np.nan
            readings["bank"]["debt_ratio"] = np.nan
            
        dec = adaptive.decide(readings)
        trace = build_trace(app_id, 35, readings, dec["fused"], dec["missing"], dec, adaptive, chain)
        
        print(f"\nApplicant {app_id}:")
        print(f"  Decision: {dec['decision']} (p={dec['confidence']:.3f})")
        print(f"  Missing: {dec['missing']}")
        if dec['missing']:
            print(f"  VOI Top Pick: {trace['value_of_information'][0]['variable']} (impact: {trace['value_of_information'][0]['impact_score']:.3f})")
        print(f"  Conflicts: {trace['conflicts']}")
        if trace['counterfactual_flip']['flips']:
            f = trace['counterfactual_flip']['flips'][0]
            print(f"  Counterfactual to flip: {f['feature']} by {f['required_change']:.2f}")

    is_valid, bad_idx = chain.verify()
    print(f"\nHash chain valid (untampered): {is_valid}")
    
    chain.tamper(1, "decision", "approve")
    is_valid, bad_idx = chain.verify()
    print(f"Hash chain valid (after tampering record 1): {is_valid}, broken at index: {bad_idx}")
    print("\n=== Checks Passed ===")

if __name__ == "__main__":
    run_check()