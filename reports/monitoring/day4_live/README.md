# Day 4 live drift experiment on AWS (28 Nov 2026), evidence

**Synthetic learners and simulated traffic only** (`source = simulated`). Nothing here is evidence
about real students.

Run on the EC2 server, release `d57cdab` (#45), through the deployed app's real inference path:
`scripts/simulate_traffic.py` → `InferenceService.predict_and_log` → `production` v2 loaded from
MLflow → monitoring DB → `monitor` (2-minute windows) → retraining trigger. Procedure: runbook
§11.4 (settings) and §13.1 (traffic). The settings were removed afterwards; the monitor is back to
15-minute windows with the trigger off.

## Timeline (UTC)

| Time | Event |
|---|---|
| 18:33 | MLflow registry backed up (`/mlflow/mlflow-backup-pre-day4.db`): versions 1, 2; `production` → 2 |
| 18:34 | Monitor restarted with `MONITORING_WINDOW_MINUTES=2`, trigger enabled (real execution, simulated cooldown 5 windows) |
| 18:34:28 | **Control phase**: 1,500 baseline rows (held-out test learners) at 2.5 rows/s |
| 18:44:56 | **Shift injected**: 900 rows with `response_time_seconds × 0.45` and `hint_count + 2` |
| 18:51:16 | Traffic ended |
| 18:51:20 | Window `w-20261128T1844Z-2m` evaluated: **trigger fired**, retrained, registered **MLflow v3** with alias `challenger` |
| 18:53–18:57 | Next three windows: `cooldown_blocked` |
| 19:00 | Settings removed, monitor back to 15-minute windows, trigger off; registry backed up again |

Every prediction came from `learner-difficulty` v2 via the `production` alias, with no fallback.

## Results

**Retraining trigger**
- Control phase (5 windows): **0 triggers**.
- Fired automatically on the first window containing shifted traffic (`w-20261128T1844Z-2m`, which
  straddles the shift), on `recent_accuracy`, `hint_count` and `response_time_seconds`
  (`trigger_events.jsonl`). Wall-clock time from shift to retrain: **6.4 min** (window close at
  18:46 plus the 5-minute label wait).
- Lifecycle: `training_status: completed` (`python_fallback`, exit 0), `registration_status:
  succeeded`, `mlflow_model_version: "3"`, `gate_status: pending_evaluation`,
  `promotion_status: not_promoted`, `production_alias_changed: false`, `status: success`.
- Lineage: MLflow v3 tags `trigger_id`, `snapshot_sha256`, `evidence_window_ids`; the model card
  records `git_commit d57cdab`, `config_sha256`, `dataset_sha256` (`challenger_model_card.json`).
- Cooldown held the next three windows (`trigger_state.json`: 1 run).

**Monitoring alerts** (`alerts.csv`: 32 critical, 4 warning, each with timestamp, window id, metric,
value and threshold)
- The injected-shift features (`hint_count`, `response_time_seconds`) alerted in **0 of 5** control
  windows and **3 of 4** shifted windows (the fourth had too little traffic).
- `topic` and `prior_interaction_count` alerted in every control window. They stay visible on the
  dashboard but are excluded from the trigger (`retrain_trigger.yaml`, #37): `topic` has 40
  categories, and the replay starts every learner at the beginning of their history.
- `f1_drop` alerted in 3 of 5 **control** windows. With ~290 labels per window, F1 varies by about
  ±0.07, so these are noise, which is why the trigger needs 1,000 labels before F1 can fire it.

**Detection report** (`detection_report.md`, `src.monitoring.detection_report`). It excludes the
straddling window, so it measures from the first fully shifted window: data drift first detected by
`hint_count` after **8.4 min**. Mean F1 0.66 before the shift and 0.62 after, ROC-AUC 0.92 → 0.90:
within window-to-window noise. As expected for a features-only shift, **there was data drift but no
clear performance degradation**. The report shows "performance detected" only because `f1_drop` also
alerted in control windows.

## Honest limitations

- Control-phase dashboard alerts were not zero (see above). Retraining false triggers were zero.
- The challenger is trained on the committed synthetic training set, not the monitoring snapshot
  (snapshot recorded for lineage only), and on EC2 training uses `python_fallback` (no `dvc`/`.git`
  in the image). See `docs/governance/drift_and_retraining.md`.
- The challenger's model card reuses the champion's `model_id` (`candidate_hgb_shifted_v2`), because
  the same training script produced it. MLflow v3 is the distinct identity; the comparison and model
  cards should name it by MLflow version.

## Files

| File | Contents |
|---|---|
| `traffic_timeline.txt` | Phase start/end times from the traffic job |
| `windows.json` | The 10 window reports (health, validity, drift, performance, alerts) |
| `alerts.csv` | Alert rows from the `alerts` table |
| `monitor_events.log` | Monitor log events: `window_evaluated`, `alert_raised`, `trigger_fired`, `trigger_blocked` |
| `trigger_events.jsonl`, `trigger_state.json` | Trigger event and cooldown state |
| `challenger_model_card.json`, `challenger_comparison.json` | Challenger card and its offline comparison from training |
| `detection_report.md`, `detection_report.json` | Detection delay and control/shift summary |

## Gate v2 comparison on the server (28 Nov, 19:06 UTC)

Run in the `monitor` container on the server: `python -m src.track_b.model_comparison
--champion-alias production --challenger-alias challenger --monitoring-db
/app/data/state/monitoring.sqlite3 --log-mlflow`. MLflow run `723513f7fa444556b373580564bb4886`.
Outputs: `reports/track_b/model_comparison_v2.json`, `promotion_decision_v2.json`,
`registry_alias_history.json`.

Both models were scored on identical rows (fingerprints match):

| Dataset | Rows | Champion v2 F1 / ROC-AUC / Brier | Challenger v3 F1 / ROC-AUC / Brier |
|---|---|---|---|
| original_test (fixed) | 8,697 | 0.7073 / 0.9351 / 0.0968 | 0.7073 / 0.9351 / 0.0968 |
| shifted_test (fixed) | 8,500 | 0.6828 / 0.9269 / 0.1056 | 0.6828 / 0.9269 / 0.1056 |
| live_window (Day 4 labelled rows) | 2,242 | 0.6649 / 0.9190 / 0.1155 | 0.6649 / 0.9190 / 0.1155 |

**Decision: `REJECT_CHALLENGER_RETAIN_CHAMPION`.** The challenger is identical to the champion: the
trigger retrains with the same deterministic script, data and seed, so it reproduces the same
model. `improvement_over_champion` fails (F1 gain 0.0 < 0.01); every quality, regression,
calibration, live-window, latency, size and data-validity criterion passes.

Two other criteria failed; neither changes the decision:
- `gate_integrity`: the check shells out to `git`, which is not in the image
  (`"error": "No such file or directory: 'git'"`). Verified on the host instead: the gate file used
  (sha256 `5c70583c…ec27`) is the version frozen in commit `acd93c0` (26 Nov 15:34 UTC), unchanged
  since, and the challenger was trained on 28 Nov 18:51 UTC. The gate was declared in advance.
- `reproducibility`: the challenger's model card records `seed: 20261015`, but
  `register_mlflow.py` does not copy the seed into the MLflow run, where the gate reads it.
  Follow-up: log `seed` as a run parameter at registration.

Then `python -m src.track_b.registry_ops reject` set alias `rejected_candidate` → v3 with tags
`status=rejected_candidate`, `gate_decision=REJECT_CHALLENGER_RETAIN_CHAMPION`. `production` stays
v2; no approval was needed because no production alias moved. Registry backed up afterwards.

## Rollback drill on the server (28 Nov, 19:10–19:18 UTC)

Goal: show that the running app follows the `production` alias without a rebuild or restart.
The `app` container stayed up throughout (48 minutes, never restarted). Each step is in
`reports/track_b/registry_alias_history.json` with time, operator and reason.

| Time (UTC) | Step | Live predictions (practice answers from a test account) |
|---|---|---|
| 19:10:34 | `registry_ops rollback --to-version 1` (production 2 → 1) | 19:12:43, 19:15:15, 19:15:28: all served by **v1**, no fallback |
| 19:16:01 | `registry_ops rollback --to-version 2` (production 1 → 2) | 19:17:30, 19:17:44: both served by **v2**, no fallback |

The app re-checks the alias at most once a minute on the prediction path and reloads in the
background, so the switch took effect within about a minute, with no rebuild or redeploy.
`production` is back on v2 and the registry was backed up afterwards.
