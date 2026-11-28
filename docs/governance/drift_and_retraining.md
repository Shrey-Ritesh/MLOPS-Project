# Governance section: Drift and Retraining (Person 2)

Input to the governance record (lead: Person 4). It covers the parts of §4.5 that come from
sliding-window drift detection, the drift/degradation experiment, and the automated retraining
trigger (Graded Topics 4 and 5). Everything here describes **synthetic** learners and simulated
traffic; nothing is evidence about real students.

Sources of truth: `configs/monitoring/thresholds.yaml` (drift thresholds),
`configs/monitoring/retrain_trigger.yaml` (trigger policy & guardrails),
`reports/monitoring/reference_profile.json` (champion reference distribution),
`src/monitoring/drift_window.py` (window evaluator), `src/monitoring/trigger.py` (trigger engine),
and `docs/devops_runbook.md` §11.4 and §13.

## 1. Drift thresholds and rationales

Declared in `configs/monitoring/thresholds.yaml` prior to running the Day 4 experiment:

| Parameter | Value | Reason |
|---|---|---|
| `window.min_predictions` | `50` | Minimum sample size required for stable quantile-based PSI computation (`< 50` yields `insufficient_data`) |
| `window.min_labeled` | `20` | Minimum ground-truth samples to display F1 and ROC-AUC on the dashboard |
| `feature_drift.psi_warn` / `psi_alert` | `0.10` / `0.20` | Conventional moderate / significant feature distribution shift thresholds |
| `feature_drift.ks_alpha` | `0.01` | 99% confidence two-sample KS test rejecting identical distributions |
| `feature_drift.min_rows_per_category` | `5` | Prevents noisy categorical PSI false alarms across 40 topics on small windows |
| `prediction_drift.psi_warn` / `psi_alert` | `0.10` / `0.15` | Early warning / severe shift in output probability distribution |
| `performance_degradation.baseline_f1` | `0.6828` | Champion (`candidate_hgb_shifted_v2`) baseline F1 on validation set |
| `performance_degradation.max_f1_drop` | `0.05` | Maximum allowable F1 drop before raising a performance alert |
| `performance_degradation.min_roc_auc` | `0.60` | Lower bound on ROC-AUC for acceptable ranking |

## 2. Retraining trigger policy and guardrails

Declared in `configs/monitoring/retrain_trigger.yaml`:

- **Trigger conditions (OR):**
  - `>= 2` non-excluded features in critical drift alert (PSI `>= 0.20`, excluding `PREDICTION_DRIFT`, `topic`, and `prior_interaction_count`).
  - `prediction_psi >= 0.20` (suppressed during inference outage/fallback incidents).
  - `performance_f1_drop >= 0.05` with `min_labeled_for_perf: 1000` (because 300-row windows at ~17% positive rate have F1 sd ≈ 0.07).
- **Guardrails:**
  - `cooldown_seconds: 21600` (6 hours in live mode; `simulated_cooldown_windows: 5` in experiment mode). **Failed runs also start the cooldown window** to prevent retry storms if MLflow or training is temporarily unavailable.
  - `max_runs_per_day: 3` safety ceiling.
  - `min_window_records: 50` (never triggers on `insufficient_data`).
- **Execution boundary:** `src/monitoring/trigger.py` stops at registering `learner-difficulty@challenger` and emits `gate_status: "pending_evaluation"`, `promotion_status: "not_promoted"`, and `production_alias_changed: false`. Gate v2 (`src/track_b/model_comparison.py`) and human-approved promotion (`src/track_b/registry_ops.py`) are separate downstream steps.

## 3. Training-data contract & EC2 runner deviation

- **Training-data contract:** Challenger training consumes the predefined synthetic shifted dataset (`data/synthetic/learner_interactions_shifted_v1.csv`, `training_data_source: "predefined_shifted_synthetic"`) to preserve `learner_key` privacy and `.meta.json` learner-level splits. The monitoring DB snapshot (`data_snapshot_sha256`) is recorded for **drift and lineage auditing only** and attached to MLflow model tags.
- **Runner deviation on EC2:** Locally and in CI, the trigger attempts `dvc repro train_challenger` (`training_runner: "dvc"`). Because the EC2 `monitor` container image does not include `dvc` or `.git`, live server runs fall back to `python -m src.track_b.train_candidate` (`training_runner: "python_fallback"`). Both runners execute the same training code and write only to the persistent retraining volume, never overwriting the committed champion.

## 4. Roles

| Responsibility | Owner |
|---|---|
| Reference profile, windowed drift metrics, traffic simulator, experiment report, retraining trigger | Person 2 |
| Monitoring scheduler, DB storage, retention, server deployment | Person 1 |
| Live inference hook, Gate v2 comparison, registry alias promotion/rollback | Person 3 |
| Admin/Grafana dashboard, approval record, governance pack assembly | Person 4 |

## 5. Known limitations

- All traffic, injected shifts (`response_time_seconds * 0.45`, `hint_count + 2`, and concept degradation), and evaluation results are **synthetic**; nothing here validates real student learning outcomes.
- Direct retraining on raw monitoring DB snapshots is deferred; current retraining uses `learner_interactions_shifted_v1.csv` while recording the DB snapshot hash for lineage.
- Local rehearsal artifacts (e.g., `mlflow.db` version numbers and `reports/drift/real_trigger_events.jsonl`) reflect local rehearsal runs; the server's MLflow registry produces its own version numbers during the live Day 4 run.
