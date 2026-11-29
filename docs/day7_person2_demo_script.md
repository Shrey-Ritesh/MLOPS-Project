# Day 7 Demo Script & Handoff: Person-2 (ML: Drift & Retraining)

**Student Role:** Person-2 (Machine Learning Engineer — Drift & Retraining)
**Topics Owned:** Graded Topic 4 (*Drift / Degradation Experiment*) & Topic 5 (*Retraining Trigger*)
**Evidence Files (live run on AWS, 28 Nov 2026):**
- `reports/drift/live_drift_experiment_report.md` and `.json` (the experiment report)
- `reports/monitoring/day4_live/` (window reports, alert rows, monitor events, `trigger_events.jsonl`, `trigger_state.json`, challenger model card, detection report)
- `reports/track_b/promotion_decision_v2.json` (what happened to the challenger)
- `configs/monitoring/thresholds.yaml`, `configs/monitoring/retrain_trigger.yaml` (committed before the run)

The offline rehearsal from `scripts/run_drift_experiment.py` is in `reports/drift/offline_rehearsal/`;
it is not the graded run.

---

## 1. Live Demonstration Script

### Presentation Step 1: Graded Topic 4 (Drift / Degradation Experiment)
1. **Explain the setup:**
   > *"We ran the experiment on the deployed system on AWS, not offline. Simulated learners — held-out test learners, never used in training — answered through the real inference path, so every prediction came from the production model in MLflow and went into the monitoring log. The monitor evaluated 2-minute windows against thresholds we committed in advance in `thresholds.yaml` and `retrain_trigger.yaml`."*
2. **Show the control phase (18:34–18:44 UTC, 1,500 rows):**
   > *"During the control phase the retraining trigger never fired. The dashboard did show alerts in every control window — from `topic` and `prior_interaction_count`, which are noisy on 300-row windows and excluded from the trigger, and from F1 noise — and we report those honestly as control-phase false alarms on the dashboard. The two features we were about to shift stayed far below the alert level."*
3. **Show the shift point and detection delay:**
   > *"At 18:44:56 we injected the documented shift: `response_time_seconds × 0.45` and `hint_count + 2`. `hint_count` PSI went from at most 0.04 to 8.25 and `response_time_seconds` from at most 0.10 to about 1.4. The trigger fired 6.4 minutes after the shift; the detection report, which ignores the window straddling the shift, measures 8.4 minutes. Most of that is the 5-minute wait for labels."*
4. **Separate data drift from performance:**
   > *"Data drift: clearly detected — the shifted features alerted in 0 of 5 control windows and 3 of 4 shifted windows. Performance: mean F1 went from 0.66 to 0.62, which is within window-to-window noise at about 290 labels per window — `f1_drop` alerted in control windows too. So this run shows data drift without a clear performance degradation, which is what you expect when only features change and the learners' difficulty choices do not. Demonstrating a performance drop would need a concept shift, which is our main limitation."*

---

### Presentation Step 2: Graded Topic 5 (Automated Retraining Trigger)
1. **Show the trigger policy and that it fired on its own:**
   > *"The policy in `retrain_trigger.yaml` fires on at least 2 feature alerts at PSI ≥ 0.20 (excluding prediction drift and the two noisy features), prediction PSI ≥ 0.20, or an F1 drop ≥ 0.05 once there are 1,000 labels. At 18:51 the monitor evaluated the first window containing shifted traffic and the trigger fired on its own — `trig_20261128_184600_8d3892`. Nobody ran training by hand."*
2. **Show the lifecycle and lineage (`trigger_events.jsonl`):**
   > *"The event records each stage: it snapshotted the window's labelled rows and hashed them; training `completed` using `python_fallback`, because the server image has no `dvc` or `.git`; registration `succeeded` as MLflow version 3 with the `challenger` alias, tagged with the trigger ID, snapshot hash and evidence window; `gate_status: pending_evaluation`, `promotion_status: not_promoted`, and `production_alias_changed: false`. The model card records the git commit of the running release."*
3. **Show cooldown protection:**
   > *"The cooldown is 5 windows — 10 minutes at 2-minute windows (6 hours in normal operation). The next three shifted windows were `cooldown_blocked`, so it retrained once."*
4. **Show what happened next (hand over to Person 3):**
   > *"Gate v2 rejected v3: it was identical to the champion, because the trigger retrains on the same committed training data with the same seed — the snapshot is recorded for lineage, not used for training. Production stayed on v2."*

---

## 2. Section 9 Handoff Document

| Prompt | Required Answer |
| :--- | :--- |
| **Which graded topic(s) did I own?** | **Topic 4 (Drift / Degradation Experiment)** and **Topic 5 (Retraining Trigger)**. |
| **What evidence shows it works?** | • `reports/drift/live_drift_experiment_report.md` & `.json` (live AWS run: detection delay, control-phase false alarms, drift vs performance)<br>• `reports/monitoring/day4_live/trigger_events.jsonl` & `trigger_state.json` (trigger lifecycle, lineage, cooldown)<br>• MLflow `learner-difficulty` v3 with lineage tags<br>• Tests: `tests/test_trigger.py`, `tests/test_monitoring_trigger_hook.py`, `tests/test_drift_window.py`, `tests/test_monitoring_detection_report.py`. |
| **What remains incomplete?** | • No concept shift, so performance degradation was not demonstrated live.<br>• The challenger is trained on the committed synthetic training set, not on the monitoring snapshot, so it reproduces the champion.<br>• On the server the trigger uses the `python_fallback` training path instead of `dvc repro`. |
| **What could fail in production?** | • Noisy small windows: categorical and F1 alerts fire without a real shift. Mitigated by excluding `topic`/`prior_interaction_count` from the trigger and requiring 1,000 labels for the F1 condition.<br>• Retraining load on the host: capped at 1 CPU / 1 GB in the `monitor` container, measured at about 9 s per run.<br>• A failed run also starts the cooldown, so a transient MLflow outage delays the next attempt; this is deliberate, to prevent retry storms. |
| **Who owns the next step and by when?** | **Person 2**: train challengers on validated recent data and add a concept-shift scenario (post-release). **Person 4**: sign the decision record for v3. |

---

> [!NOTE]
> **Release Language:** All models and traffic streams are explicitly documented as **SYNTHETIC** learner data. They validate the autonomous MLOps loop, not claims about real students.
