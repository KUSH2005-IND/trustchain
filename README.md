# TrustChain: a loan-decision engine that audits its own evidence

**Problem.** A decision system fuses several imperfect data sources. When one source silently goes wrong (drifts, freezes, gets noisy), nothing crashes and nothing flags it. The decisions just get worse, and nobody can say why.

**What TrustChain does.**
1. Estimates how reliable each source is **without any labels**, by checking each source against the consensus of the others.
2. **Detects** a silently faulty source, **quarantines** it (its evidence is excluded from every fusion), keeps watching it, and **readmits** it after sustained agreement.
3. Produces a **per-decision explanation** (evidence, source weights, conflicts, counterfactual) and writes every decision and later outcome into a **hash-chained audit log**. Tampering with the log is detected.
4. **Learns from outcomes:** every outcome that arrives is compared with the probability the system predicted, and later probabilities (and so confidences) are recalibrated. This catches changes in the world that no data source can reveal.
5. **Judges each source by its outcomes, independently of trust:** for every applicant whose outcome has arrived it asks whether the prediction would have been better without that source. A source whose evidence makes predictions measurably worse is named as the culprit. This is a slower, label-based confirmation of the label-free alarm.

All data is **synthetic** (see Limits).

## Quick start
```
pip install -r requirements.txt
python app.py            # dashboard at http://127.0.0.1:8000
python experiment.py     # reproduces the results below (about 4 min)
python recal_experiment.py   # outcome feedback vs none (about 3 min)
python attribution_experiment.py   # do outcomes name the faulty source? (about 3 min)
python check_quarantine.py   # detection and recovery checks (dev seeds)
```
The dashboard serves Chart.js 4.4.1 and vis-network 9.1.9 from `static/`, so it works offline.

## Demo path (about 90 s)
Next step / Auto-run about 30 steps, then **Inject drift (bank)**. Watch the bank's trust fall and the banner switch to *Quarantined*. Open a decision trace and look at `excluded_sources`. Click **Repair bank** and watch it be readmitted. Then click **World gets riskier** and watch "Recent ECE, same model without feedback" climb while "with outcome feedback" recovers as outcomes arrive. Then **Tamper with log**, then **Verify chain**, and see the break at the altered record.

## Design
| file | role |
|---|---|
| `sim.py` | Simulator: 4 sources (declared, bank, bureau, employer). Each variable (income, debt ratio, credit history) is reported by exactly 3 sources. Missing data. Fault injection: drift, noise, stuck, plus repair. |
| `trust.py` | Label-free trust tracking on consensus residuals; alarm, quarantine and readmission state machine. |
| `engine.py` | Trust-weighted fusion, calibrated logistic model, three-way decision (approve / decline / abstain), explanations, counterfactuals. |
| `experiment.py` | Five methods, six conditions, held-out seeds, bootstrap CIs. |
| `recal_experiment.py` | Outcome feedback vs none: world shift, source drift, no fault. |
| `feedback.py`, `attribution.py` | Outcome-based source attribution (leave-one-source-out log-loss). |
| `attribution_experiment.py` | Does the outcome-based test name the right source? |
| `app.py` | FastAPI backend and the dashboard. |

**Trust.** For each variable the three reporters are compared with their median. A source's squared standardised residual is tracked as an exponentially weighted mean; trust is 1/max(1, that mean). An alarm needs the value to stay at or above 3 for 2 consecutive steps. The worst source is then quarantined, the other sources are re-scored against each other, and the quarantined source is watched against the remaining consensus. Readmission needs 15 consecutive steps in agreement.

**Honest evaluation.** Decisions are made at decision time and scored only when outcomes arrive (30 steps later in the experiment). Seeds 0 to 9 were used for development. The numbers below use seeds 100 to 119, which were untouched. Intervals are 95% bootstrap CIs over seeds.

## Results (20 held-out seeds)
Expected cost per applicant, lower is better. The bank is faulty from step 40; decision steps 40 to 89.

| condition | static | median | soft | **quarantine** | oracle |
|---|---|---|---|---|---|
| no fault | 0.527 | 0.527 | 0.529 | 0.529 | 0.527 |
| drift 0.4 | 0.542 | 0.545 | 0.537 | **0.532** | 0.531 |
| drift 0.8 | 0.580 | 0.567 | 0.540 | **0.533** | 0.531 |
| drift 1.2 | 0.623 | 0.586 | 0.542 | **0.532** | 0.531 |
| noise 0.2 | 0.529 | 0.532 | 0.532 | 0.532 | 0.531 |
| stuck | 0.545 | 0.545 | 0.534 | 0.532 | 0.531 |

*static* = equal weights. *median* = median of the sources. *soft* = trust down-weighting without quarantine. *oracle* = told which source is faulty.

Cost saved by quarantine (positive is better):

| condition | vs static | vs median |
|---|---|---|
| drift 0.4 | +0.010 [+0.005, +0.015] | +0.013 [+0.008, +0.019] |
| drift 0.8 | +0.047 [+0.038, +0.057] | +0.034 [+0.027, +0.043] |
| drift 1.2 | +0.091 [+0.080, +0.102] | +0.054 [+0.046, +0.062] |
| noise 0.2 | -0.004 [-0.007, -0.001] | -0.000 [-0.004, +0.004] |
| stuck | +0.013 [-0.000, +0.025] | +0.013 [+0.004, +0.022] |

**Detection (no labels used, main experiment):** the faulty source was quarantined in 20 of 20 runs for every fault type, with 0 false or early quarantines in 20 clean runs. Median delay 3 to 9 steps. **Recovery** (development seeds, fault repaired at step 80): readmitted 10 of 10 per source, 26 to 37 steps after repair.

For drift, quarantine is within about 0.002 of the oracle.

## Outcome feedback (20 held-out seeds)
Same system with and without feeding arrived outcomes into a recalibrator (Platt scaling on the logit of the raw probability, rolling window of the last 600 scored cases, refit every 50). It only ever sees cases that were already decided, so there is no look-ahead. Outcomes arrive 10 steps after the decision in this experiment (30 in the main one) and the world changes at step 40.

"Shift" means the world gets riskier at step 40 (default-model intercept +0.8, about 20% to 33% default rate). It changes outcomes only, so no source can reveal it and the label-free trust tracker cannot see it. I designed this scenario because it is where outcome feedback is the only possible signal.

| decision steps 80-149 | no feedback | outcome feedback | gain (95% CI) |
|---|---|---|---|
| **shift** ECE | 0.126 | 0.016 | +0.110 [+0.103, +0.117] |
| **shift** cost | 0.675 | 0.536 | +0.139 [+0.126, +0.154] |
| no fault, ECE | 0.018 | 0.013 | +0.005 [+0.002, +0.009] |
| no fault, cost | 0.517 | 0.516 | +0.000 [-0.004, +0.004] |
| bank drift 0.8, ECE | 0.021 | 0.012 | +0.009 [+0.005, +0.013] |
| bank drift 0.8, cost | 0.522 | 0.517 | +0.005 [+0.001, +0.010] |

Without feedback the model under-predicts defaults by 0.126 on average after the shift (it is over-confident). With feedback the bias is about +0.003. During the first roughly 30 steps after the shift the system has seen too few new outcomes to adapt, which is the cost of the outcome delay. Where nothing changes, feedback does no harm.

## Outcome-based source attribution (20 held-out seeds)
For each source, `harm = mean(logloss with the source - logloss without it)` over the last 600 applicants whose outcome has arrived, with all sources at equal weight and no quarantine, so it judges the source's evidence at face value and works even while the source is quarantined. It uses no trust scores. A source is named culprit when its mean harm is more than 4 standard errors above 0 (z = 4 was chosen on development seeds because z = 2 gave false alarms in 7 of 10 clean runs: the test is repeated after every batch). Harm is in nats per applicant: above 0 means the source hurts, below 0 means it helps.

25 applicants per step, outcomes 5 steps later, bank faulty from step 40:

| condition | right source named | median delay | wrong source named | mean harm: faulty / others |
|---|---|---|---|---|
| no fault | - | - | 0/20 | -0.002 / -0.001 |
| drift 0.4 | 3/20 | 75 steps | 0/20 | +0.005 / -0.004 |
| drift 0.8 | 8/20 | 52 steps | 0/20 | +0.020 / -0.013 |
| drift 1.2 | 17/20 | 35 steps | 0/20 | +0.040 / -0.024 |
| noise 0.2 | 0/20 | - | 0/20 | -0.001 / -0.002 |
| stuck | 9/20 | 38 steps | 0/20 | +0.018 / -0.019 |

(Runs end 110 steps after onset, so "named right" counts only those confirmed within that horizon.) The test is **precise but slow and not very sensitive**: it never named a wrong source in 120 runs, and the average harm points the right way for every drift and stuck fault, but small faults take longer than the run to confirm. The label-free alarm quarantines in 3 to 9 steps; outcomes are a later, independent confirmation, not a replacement. Noise faults are not confirmed at all, matching the finding that removing a noisy source does not pay off.

## Limits and caveats (please read)
- **Outcome-based attribution is slow and conservative** (see the table above): small drifts and noise are not confirmed within about 100 steps. The threshold was tuned on development seeds only. It needs outcomes to have arrived, so it cannot act first.
- **Equal-weight counterfactual:** the harm test removes one source at a time and re-predicts with the same model. It cannot judge a source that is the only reporter of a variable, and it ignores how the rest of the pipeline reweights evidence.
- **Outcome feedback fixes the probability scale, not the cause.** It cannot say why the world changed, and one abrupt shift of one size is the only scenario tested. Gradual changes, very rare defaults and very short windows were not tested.
- **Synthetic data and simulated sources.** The results show the mechanism works on a controlled simulator. They do not show it works on real lending data.
- **Noise faults:** quarantine detects them (20 of 20) but does **not** improve cost. It is 0.004 worse than static, with a CI that just excludes zero.
- **Stuck fault definition changed during development.** My first version froze the source at fixed population-typical values. That is a nearly harmless fault, because it pulls estimates toward the mean, and under it the static baseline beat quarantine (static 0.514 vs quarantine 0.531; quarantine -0.017 [-0.021, -0.013] vs static). I judged that fault unrealistic and replaced it with "freezes at one stale reading", which matches a frozen data feed. Under the new definition quarantine ties or wins, but its interval against static (+0.013 [-0.000, +0.025]) includes zero, so I do not claim a win. The change was made after looking at development-seed results.
- **No-fault cost:** quarantine is 0.003 worse than static (interval includes zero).
- **Each variable has exactly 3 reporting sources.** Consensus-based trust needs overlap; with fewer sources it cannot tell which one is wrong.
- **Assumes clean commissioning:** the first 20 steps are assumed fault-free.
- **One fault at a time.** Simultaneous faults in several sources are not tested.
- **The cost numbers are assumptions:** approving a defaulter 4.0, declining a good applicant 1.0, abstaining 0.5; decline above p(default) 0.25 with an abstain band of 0.20 to 0.30. Different costs give different absolute numbers.
- **Missing-data handling:** if a variable has no usable source, the system abstains rather than guesses.
- The hash chain proves the log was *altered after writing*. It does not prove the original entries were truthful.

## AI assistance
This project was built with AI assistance (Claude). Experiment design, results and limits above were verified by running the code; reproduce them with the commands in Quick start.
