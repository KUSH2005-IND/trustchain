"""Check script for Step 5: Outcome loop and blame attribution."""
import numpy as np
from sim import Simulator, SOURCE_NAMES
from trust import TrustTracker
from engine import DecisionEngine
from feedback import FeedbackLoop

def run_check():
    print("=== Step 5 Check: Blame Attribution ===")
    sim = Simulator(seed=42, n_steps=80, batch_size=50, outcome_delay=30)
    sim.add_drift(source="bank", start=30, magnitude=0.4, ramp=10)

    tracker = TrustTracker(warmup=20)
    feedback = FeedbackLoop()

    batches, truths = [], []
    for i in range(30):
        batches.append(sim.batch(i))
        truths.append(sim.truth(i))
        tracker.observe(sim.batch(i))

    adaptive = DecisionEngine(tracker, is_static=False)
    adaptive.train(batches, truths)

    print("\nRunning stream with drift...")

    for i in range(30, 80):
        batch = sim.batch(i)
        tracker.observe(batch)
        revealed = sim.revealed(i)

        if revealed is not None:
            ids, outcomes = revealed
            src_batch = sim.batch(i - 30)
            for j, app_id in enumerate(ids):
                idx = int(np.where(src_batch.ids == app_id)[0][0])
                readings = {s: {v: src_batch.readings[s][v][idx]
                                for v in src_batch.readings[s]}
                            for s in SOURCE_NAMES}

                dec = adaptive.decide(readings)
                outcome = int(outcomes[j])

                feedback.update(
                    decision=dec["decision"],
                    outcome=outcome,
                    trust_tracker=tracker,
                    step=i,
                )

        if i in (35, 50, 70):
            culprit = feedback.get_culprit(threshold=0.35)
            print(f"Step {i:2d} | Blame: {feedback.status()} | Culprit: {culprit}")

    final_culprit = feedback.get_culprit(threshold=0.35)
    print(f"\nFinal attribution: {final_culprit}")
    assert final_culprit == "bank", f"Expected 'bank', got '{final_culprit}'"
    print("=== Step 5 Passed ===")

if __name__ == "__main__":
    run_check()