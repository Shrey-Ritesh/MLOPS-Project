# Drift and Performance Degradation Experiment: live run on AWS

**Experiment ID:** `exp_live_aws_20261128_1834`
**Run on:** EC2 server, release #45 (`d57cdab`), 28 Nov 2026, 18:34–19:00 UTC
**Shift injected at:** `2026-11-28T18:44:56Z`
**Owner:** Person 2 (ML: Drift & Retraining). Run with Person 1 (monitoring and server).
**Synthetic data notice:** synthetic learners and simulated traffic only (`source = simulated`).
Nothing here is evidence about real students.

Raw evidence: `reports/monitoring/day4_live/` (window reports, alert rows, monitor events, trigger
event and state, challenger model card, detection report). The earlier offline rehearsal produced
by `scripts/run_drift_experiment.py` is kept in `reports/drift/offline_rehearsal/`; it is not the
graded run.

---

## 1. Hypothesis and result

**Hypothesis:** when live traffic moves from the champion's baseline distribution to a documented
input shift, windowed monitoring separates the two regimes: data drift is detected within about one
window of the shift, the retraining trigger fires on its own (not during the control phase), and the
cooldown stops repeated firing.

| Criterion | Result |
|---|---|
| Shift detected as data drift | **Yes.** `hint_count` and `response_time_seconds` alerted in 0 of 5 control windows and 3 of 4 shifted windows (the fourth had no traffic). |
| Trigger fired automatically | **Yes.** On the first window containing shifted traffic, 6.4 min after the shift. Nobody ran training by hand. |
| No trigger in the control phase | **Yes.** 0 triggers in 5 control windows. |
| Cooldown held | **Yes.** The next 3 windows were `cooldown_blocked`. |
| Performance degradation | **Not observed.** F1 stayed within window-to-window noise (§3.2). Expected for a features-only shift. |
| Control phase free of dashboard alerts | **No.** Every control window had dashboard alerts (§4). None reached the trigger. |

## 2. Design

**Path:** `scripts/simulate_traffic.py` running in the deployed `app` container →
`InferenceService.predict_and_log(source="simulated")` → `learner-difficulty` v2 loaded from MLflow
by the `production` alias → monitoring DB → `monitor` service (2-minute windows, 5-minute label wait)
→ retraining trigger (`configs/monitoring/retrain_trigger.yaml`, thresholds committed before the run).

**Traffic:** held-out **test** learners of `learner_interactions_shifted_v1.csv` (the champion's
dataset; none of these learners were used for training), each replayed in interaction order so the
label joiner can join `next_interaction_lower_difficulty` labels. 2.5 rows/s, about 300 rows per
window. Every prediction came from v2 with no fallback.

| Phase | UTC | Rows | Traffic |
|---|---|---|---|
| Control | 18:34:28 – 18:44:56 | 1,500 | Baseline (unchanged features) |
| Shifted | 18:44:56 – 18:51:16 | 900 | Same learners' distribution with `response_time_seconds × 0.45` and `hint_count + 2` (faster answers, more hints) |

The shift changes **features only**; the learners' difficulty choices, and therefore the labels,
are unchanged.

## 3. Results, data drift and performance kept separate

Per-window values (from `reports/monitoring/day4_live/windows.json`; PSI alert level 0.20):

| Window (start) | Phase | Predictions | Labelled | PSI `hint_count` | PSI `response_time_seconds` | Prediction PSI | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| 18:34 | control | 210 | 210 | 0.037 | 0.097 | 0.115 | 0.796 | 0.956 |
| 18:36 | control | 289 | 289 | 0.002 | 0.033 | 0.024 | 0.585 | 0.908 |
| 18:38 | control | 289 | 289 | 0.008 | 0.019 | 0.029 | 0.598 | 0.928 |
| 18:40 | control | 289 | 289 | 0.015 | 0.011 | 0.027 | 0.622 | 0.879 |
| 18:42 | control | 289 | 289 | 0.033 | 0.055 | 0.019 | 0.712 | 0.934 |
| 18:44 | straddles the shift | 276 | 176 | **1.011** | **0.377** | 0.082 | 0.773 | 0.938 |
| 18:46 | shifted | 289 | 289 | **8.252** | **1.403** | 0.047 | 0.608 | 0.917 |
| 18:48 | shifted | 289 | 289 | **8.252** | **1.462** | 0.024 | 0.575 | 0.880 |
| 18:50 | shifted | 180 | 120 | **8.252** | **1.388** | 0.020 | 0.667 | 0.902 |
| 18:52 | after traffic | 0 | 0 | – | – | – | – | – |

### 3.1 Data drift

- The two injected features stay far below the alert level in every control window (max PSI 0.097)
  and jump far above it from the first shifted window on (`hint_count` 8.25, `response_time_seconds`
  ≥ 1.39).
- **Detection delay:**
  - to the retraining trigger: **6.4 min** (shift 18:44:56 → straddling window closes 18:46 →
    evaluated 18:51:20 after the 5-minute label wait);
  - in the detection report, which ignores the straddling window: **8.4 min** (first fully shifted
    window evaluated 18:53:20).
  Most of the delay is the deliberate label wait, not the window length.
- Prediction PSI stayed below its 0.15 alert level throughout: the model's output distribution
  barely moved, even though its inputs did.

### 3.2 Performance

- Mean over windows: F1 **0.663** before the shift, **0.616** after; ROC-AUC 0.921 → 0.900;
  Brier 0.109 → 0.126 (`detection_report.json`).
- With about 290 labels per window, F1 varies by roughly ±0.07 from window to window (control
  windows alone range from 0.585 to 0.796), so the difference is within noise.
- `f1_drop` alerts fired in 3 of 5 **control** windows and 2 of 4 shifted windows, so they do not
  separate the regimes. This is why the trigger requires 1,000 labels before an F1 drop can fire
  it (`min_labeled_for_perf`, #37).
- **Conclusion: data drift without a clear performance degradation.** Expected, because the shift
  changes features but not the difficulty choices that define the labels. Showing a real
  performance drop would need a concept shift (changing the replayed difficulty choices), which this
  run did not include.

## 4. Control-phase alerts (false alarms)

| | Count |
|---|---|
| Retraining triggers in the control phase | **0** |
| Control windows with at least one drift or performance alert on the dashboard | **5 of 5** |

Sources of the control-phase alerts:
- `topic` (40 categories) and `prior_interaction_count` alerted in every control window. The replay
  starts every learner at the beginning of their history, and 300 rows spread over 40 topics give a
  noisy categorical PSI. Both stay visible on the dashboard but are excluded from the trigger
  (`exclude_features_from_trigger`, #37).
- `recent_accuracy` alerted in the first control window (PSI 3.42): the first rows of every
  replayed learner carry the session-start value. It did not recur.
- `f1_drop` in 3 control windows: sampling noise (§3.2).

## 5. Retraining trigger and lineage

From `reports/monitoring/day4_live/trigger_events.jsonl`:

| Field | Value |
|---|---|
| `trigger_id` | `trig_20261128_184600_8d3892` |
| `condition_met` | `feature_drift_exceeded_threshold` on `recent_accuracy`, `hint_count`, `response_time_seconds` |
| `evidence_window_ids` | `w-20261128T1844Z-2m` |
| `data_snapshot_sha256` | `8d1da492…f28a9` (monitoring rows, recorded for lineage) |
| `training_status` / `training_runner` | `completed` / `python_fallback` (exit 0) |
| `registration_status` / `mlflow_model_version` | `succeeded` / `3` (alias `challenger`) |
| `gate_status` / `promotion_status` | `pending_evaluation` / `not_promoted` |
| `production_alias_changed` | `false` |
| `cooldown_until` | `2026-11-28T18:56:00Z` (5 simulated windows × 2 min) |

The condition counted `recent_accuracy` alongside the two injected features. The two injected
features alone meet the rule (at least 2 features at PSI ≥ 0.20), so the trigger would have fired
without it.

Lineage on the challenger: MLflow v3 tags `trigger_id`, `snapshot_sha256`, `evidence_window_ids`;
the model card records `git_commit d57cdab`, `config_sha256`, `dataset_sha256`, `seed 20261015`.

**Downstream:** gate v2 rejected v3 (`REJECT_CHALLENGER_RETAIN_CHAMPION`, identical metrics to the
champion; `reports/track_b/promotion_decision_v2.json`, MLflow run `723513f7…`), and `production`
stays v2. See `docs/governance/decision_record_challenger_v3.md`.

## 6. Limitations

- **Synthetic data only**; small windows (about 300 rows), one run, one shift.
- **No concept shift**, so the experiment demonstrates detection of data drift, not of performance
  degradation.
- **Training data:** the challenger is trained on the committed synthetic training set, not on the
  monitoring snapshot (recorded for lineage only), so it reproduces the champion. A future design
  should train on validated recent data.
- **DVC on the server:** the image has no `dvc` or `.git`, so the trigger uses the documented
  fallback (`python -m src.track_b.train_candidate`) instead of `dvc repro train_challenger`.
- **Detection delay** is dominated by the 5-minute label wait; a faster data-drift path could
  evaluate features before labels arrive.
- **Reproduction on the release build:** release #51 changed only the dashboard adapter; the app,
  inference, monitor and trigger code are identical to the build this run used (#45), so this run
  is the release-build record.
