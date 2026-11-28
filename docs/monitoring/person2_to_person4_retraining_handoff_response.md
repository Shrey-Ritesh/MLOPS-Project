# Person 2 Response to Team: Retraining Pipeline Lifecycle, Review Fixes & Verification

**From:** Person 2 (ML: Drift & Retraining)  
**To:** Person 4 (Dashboard & Governance Lead), Person 1 (Monitoring & Ops), Person 3 (Inference & Comparison)  
**Branch:** `fix/trigger-lifecycle-status` (branched cleanly from `origin/dev`, ready for PR to `dev`)  
**In response to:** *Person 2 Handoff: Retraining Pipeline Gaps Blocking Person 4 Dashboarding* and PR review feedback

---

## 1. Summary of Completed Changes

All Person 2 action items from the handoff and follow-up review are now implemented on `fix/trigger-lifecycle-status`:

1. **Confirmed training-data contract (`§2.2`, `§3.1`):**
   - Challenger retraining intentionally uses the **predefined synthetic shifted dataset** (`data/synthetic/learner_interactions_shifted_v1.csv`, `training_data_source: "predefined_shifted_synthetic"`), preserving `learner_key` privacy and `.meta.json` learner-level splits.
   - The monitoring DB snapshot (`data_snapshot_sha256`, `snapshot_source: "monitoring_db"`) is recorded for **drift/lineage auditing only** and attached to MLflow tags—it is **not** consumed as the training CSV.
   - Documented in `docs/devops_runbook.md` (§13.2) and `docs/governance/drift_and_retraining.md` (§3), and emitted in every `trigger_events.jsonl` record.

2. **Scheduler & trigger alignment (`§2.1`):**
   - Branched cleanly from `origin/dev` (after `#38`, `#40`, `#42`); `src/monitoring/scheduler.py` (`_maybe_trigger()`) and `configs/monitoring/retrain_trigger.yaml` are aligned and active.

3. **Dry-run separation & DVC/training execution evidence (`§2.3`, `§3.2`):**
   - Dry-run (`execute_pipeline=False`) now emits `"status": "dry_run"` with `"training_status": "skipped_dry_run"`, `"registration_status": "skipped_dry_run"`, and `"gate_status": "skipped_dry_run"` (never `"success"`).
   - Updated both dry-run assertions in `tests/test_monitoring_trigger_hook.py` (lines ~170 and ~279) and `tests/test_trigger.py` to expect `"dry_run"`.
   - Real runs record `correlation_id` (an application-level correlation ID, also kept in `pipeline_run_id` for backward compatibility) plus actual execution evidence:
     - `training_status`: `"completed"` | `"failed"` | `"skipped_dry_run"`
     - `training_runner`: `"dvc"` | `"python_fallback"` | `null` (on EC2, the `monitor` container image has no `dvc`/`.git`, so live server runs use `python_fallback` — explicitly documented as a deviation in `docs/devops_runbook.md` and `docs/governance/drift_and_retraining.md`)
     - `training_command`: exact command executed
     - `training_exit_code`: integer exit code

4. **Explicit MLflow registration handling & privacy-safe errors (`§2.4`, `§3.3`):**
   - `src/monitoring/trigger.py` records `registration_status` (`"succeeded"` | `"failed"` | `"unchanged_version"` | `"skipped_dry_run"` | `"skipped_on_training_failure"`), `registration_exit_code`, `registration_error`, `mlflow_model_name` (`"learner-difficulty"`), and `mlflow_model_version`.
   - If MLflow registration fails or creates no new version, top-level `status` becomes `"partial_failure"` and `gate_status` becomes `"blocked_registration_failed"`—it **never** reports `"success"`.
   - **Privacy-safe error fields:** Training failures record `"status": "failed"` and `"error_type"` (exception class name only, no raw exception text). `registration_error` is restricted to the **last non-empty line of stderr/stdout, truncated to 200 characters**.

5. **Cooldown-on-failure policy (`configs/monitoring/retrain_trigger.yaml`):**
   - Stated explicitly in `configs/monitoring/retrain_trigger.yaml`, `docs/devops_runbook.md`, and `docs/governance/drift_and_retraining.md`: failed runs also start the cooldown window (`cooldown_seconds: 21600` / `simulated_cooldown_windows: 5`) to prevent retry storms when MLflow or training is temporarily unavailable.

6. **Evaluation & promotion boundary (`§2.5`, `§3.4`):**
   - `trigger.py` stops at registering `learner-difficulty@challenger` and always emits `gate_status` (`"pending_evaluation"` | `"skipped_dry_run"` | `"blocked_registration_failed"` | `"not_run"`), `promotion_status: "not_promoted"`, and `production_alias_changed: false`.
   - Promotion Gate v2 (`python -m src.track_b.model_comparison`) and human-approved promotion (`python -m src.track_b.registry_ops promote`) remain separate downstream steps owned by Person 3 / Person 4.

7. **Governance section (`docs/governance/drift_and_retraining.md`):**
   - Written in the same layout as `docs/governance/logging_and_monitoring.md` (thresholds & rationales, trigger policy & guardrails, training-data contract & EC2 `python_fallback` deviation, roles, limitations).

---

## 2. `trigger_events.jsonl` Lifecycle Schema for Dashboarding

*(Live server path via `#42`: `/app/data/state/retraining/trigger_events.jsonl` via `DASHBOARD_TRIGGER_EVENTS_PATH`)*

| Field | Values | Dashboard Interpretation |
| :--- | :--- | :--- |
| `status` | `"dry_run"`, `"success"`, `"partial_failure"`, `"cooldown_blocked"`, `"failed"` | Overall trigger lifecycle outcome |
| `error_type` | Exception class name (only when `status == "failed"`) | Privacy-safe failure class without raw message |
| `training_status` | `"completed"`, `"failed"`, `"skipped_dry_run"` | Challenger training stage state |
| `training_runner` | `"dvc"`, `"python_fallback"`, `null` | Runner used (`python_fallback` expected on EC2) |
| `training_data_source` | `"predefined_shifted_synthetic"` | Explicit training-data contract |
| `registration_status` | `"succeeded"`, `"failed"`, `"unchanged_version"`, `"skipped_dry_run"`, `"skipped_on_training_failure"` | MLflow `@challenger` registration state |
| `registration_error` | Last line of stderr/stdout (<= 200 chars) or `null` | Concise registration failure reason |
| `mlflow_model_name` | `"learner-difficulty"` | Registered MLflow model name |
| `mlflow_model_version` | Registered version string (from active MLflow store) or `null` | Confirmed registered challenger version |
| `gate_status` | `"pending_evaluation"`, `"skipped_dry_run"`, `"blocked_registration_failed"`, `"not_run"` | Gate v2 readiness from trigger side |
| `promotion_status` | `"not_promoted"` | Trigger never promotes to `@production` |
| `production_alias_changed` | `false` | Confirms `@production` is untouched |

---

## 3. Reproducible Verification Evidence (`fix/trigger-lifecycle-status`)

- **Lint (CI check):** `ruff check --select E9,F63,F7,F82 src tests app.py` → **All checks passed!**
- **Automated test suites:** **197 passed in 103.19s** across 17 test files (`tests/test_trigger.py`, `tests/test_monitoring_trigger_hook.py`, `tests/test_drift_window.py`, `tests/test_monitoring_detection_report.py`, `tests/test_monitoring_integration.py`, `tests/test_monitoring_contract.py`, `tests/test_monitoring_failures.py`, `tests/test_monitoring_fixtures.py`, `tests/test_monitoring_logging.py`, `tests/test_monitoring_retention.py`, `tests/test_monitoring_status.py`, `tests/test_monitoring_window.py`, `tests/test_track_b.py`, `tests/test_model_comparison.py`, `tests/test_live_inference.py`, `tests/test_compose_mlflow.py`, `tests/test_failure_paths.py`). *(Note: `tests/test_api_hardening.py` hung on `TestClient(app)` inside the Windows sandbox environment and will run in GitHub Actions CI on PR.)*
- **Dry-run experiment trace (`reports/drift/trigger_events.jsonl`):**
  - `trig_20261126_104500_33d261` → `status: "dry_run"`, `training_status: "skipped_dry_run"`, `registration_status: "skipped_dry_run"`, `gate_status: "skipped_dry_run"`, `production_alias_changed: false`.
  - Logged to local MLflow (`sqlite:///mlflow.db`, local rehearsal `run_id=f4657ce58e854d72ab62620e200dc83a`).
- **Local rehearsal of real execution + Gate v2 *(local `mlflow.db` rehearsal only — not the live EC2 server run)*:**
  - Verified `execute_pipeline=True` created a distinct challenger version in local `mlflow.db` (`registration_status: "succeeded"`, `gate_status: "pending_evaluation"`, `production_alias_changed: false`), followed by `python -m src.track_b.model_comparison --champion-alias production --challenger-alias challenger --monitoring-db data/monitoring/drift_experiment.sqlite3 --log-mlflow` (`live_window_quality: PASS`, `DECISION: REJECT_CHALLENGER_RETAIN_CHAMPION`, `@production` unchanged).
  - Local rehearsal files (`reports/drift/real_trigger_events.jsonl`, `real_trigger_state.json`) are intentionally excluded from the PR so only live Day 4 server results represent the server registry.

---

## 4. Remaining Cross-Team Steps After PR Merge to `dev`

1. **Person 4 (Grafana follow-up):** Add the new `trigger_events.jsonl` fields (`training_status`, `training_runner`, `registration_status`, `gate_status`, `promotion_status`, `production_alias_changed`) to the dashboard adapter/panel (path `/app/data/state/retraining/trigger_events.jsonl` is already wired via `#42`).
2. **Person 2 + Person 1 (Live Day 4 AWS run):** Enable `MONITORING_TRIGGER_ENABLED=1` and `MONITORING_TRIGGER_SIMULATED=1`, replay baseline + shifted traffic via `scripts/simulate_traffic.py` in the `app` container, capture the **live server** MLflow challenger version/run IDs, and update the final experiment report with server numbers.
3. **Person 2 + Person 3 (Gate v2 & Governance):** Run `src.track_b.model_comparison` on the live server challenger + `monitoring.sqlite3`, complete Topic 1 & Topic 6 peer reviews, and run the Day 6 release-build repro after `dev` → `main`.
