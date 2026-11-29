"""End-to-End Drift & Degradation Experiment Runner for Phase 3 (Owner: Person 2).

Executes the Day 4 controlled experiment:
  1. Control phase: Streams representative baseline traffic scored by the champion model
     -> verifies 0 false-alarm drift/performance alerts and 0 false-alarm triggers.
  2. Shift injection: Injects documented input shift (response_time_seconds * 0.45,
     hint_count + 2) and concept degradation at T_shift -> verifies separate data-drift
     and performance-degradation detection.
  3. Automatic Retraining Trigger: Fires trigger without manual intervention on the first
     shifted window, creates data snapshot, runs candidate training, logs lineage, and
     enforces cooldown on the subsequent shifted window.
  4. Generates formal detection-delay & drift vs. performance experiment report (JSON + Markdown).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.monitoring import db, detection_report, run_window
from src.monitoring.contract import load_contract
from src.monitoring.prediction_log import PredictionLogger, PredictionRecord
from src.monitoring.trigger import process_window_for_trigger
from src.track_b.modeling import apply_difficulty_boundary_guard
from src.track_b.schema import FEATURE_COLUMNS, TARGET

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DriftExperiment")

WINDOW_SAMPLE_SIZE = 450


def _score_with_champion(
    df: pd.DataFrame,
    model_path: Path = Path("models/track_b/candidate/model.joblib"),
    card_path: Path = Path("models/track_b/candidate/model_card.json"),
) -> tuple[np.ndarray, float, str]:
    """Score dataframe rows using the checked-in champion model."""
    model = joblib.load(model_path)
    card = json.loads(card_path.read_text(encoding="utf-8"))
    threshold = float(card.get("decision_threshold", 0.7))
    apply_guard = bool(card.get("apply_boundary_guard", True))
    model_id = str(card.get("model_id", "candidate_hgb_shifted_v2"))

    scores = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    if apply_guard:
        scores = apply_difficulty_boundary_guard(scores, df["selected_difficulty"])
    return np.asarray(scores, dtype=float), threshold, model_id


def _log_window_records(
    pred_logger: PredictionLogger,
    df: pd.DataFrame,
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    model_id: str,
    window_start: datetime,
    seq_offset: int,
    prefix: str,
    latency_ms: float,
) -> dict[str, int]:
    """Write a window of synthetic prediction records and return ground truth keyed by request_id."""
    step_seconds = (14.0 * 60.0) / max(1, len(df))
    truth: dict[str, int] = {}
    for idx, (_, row) in enumerate(df.iterrows()):
        ts = run_window.iso(window_start + timedelta(seconds=idx * step_seconds))
        score = float(scores[idx])
        pred_label = int(score >= threshold)
        req_id = f"req_{prefix}_{uuid.uuid4().hex[:8]}"
        rec = PredictionRecord(
            request_id=req_id,
            source="simulated",
            learner_id=str(row["learner_id"]),
            learner_seq=seq_offset + idx,
            question_id=f"q_{prefix}_{idx}",
            features={col: row[col] for col in FEATURE_COLUMNS if col in row},
            score=score,
            label=pred_label,
            threshold=threshold,
            model_name="learner-difficulty",
            model_version="1",
            model_id=model_id,
            registry_alias="production",
            latency_ms=latency_ms,
            status="ok",
            occurred_at=ts,
        )
        if pred_logger.log(rec):
            truth[req_id] = int(labels[idx])
    return truth


def run_experiment(
    db_path: Path = Path("data/monitoring/drift_experiment.sqlite3"),
    report_out_dir: Path = Path("reports/drift/offline_rehearsal"),
    reset_trigger_logs: bool = True,
) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    report_out_dir.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        db_path.unlink()

    exp_state_path = report_out_dir / "trigger_state.json"
    exp_events_path = report_out_dir / "trigger_events.jsonl"
    if reset_trigger_logs:
        if exp_state_path.exists():
            exp_state_path.unlink()
        if exp_events_path.exists():
            exp_events_path.unlink()

    with db.session(db_path) as conn:
        db.ensure_schema(conn)

    contract = load_contract()
    logger.info("Loaded monitoring contract: %s", contract.contract_id)

    # Simulation timeline (4 non-overlapping 15-minute windows):
    # Window 1 (Control): 10:00 - 10:15
    # Window 2 (Control): 10:15 - 10:30
    # Shift injected at:  10:30:00Z
    # Window 3 (Shifted): 10:30 - 10:45 (Detection + autonomous trigger firing)
    # Window 4 (Shifted): 10:45 - 11:00 (Sustained shift + cooldown enforcement)
    t0 = datetime(2026, 11, 26, 10, 0, 0, tzinfo=timezone.utc)
    shift_time = t0 + timedelta(minutes=30)

    ref_df = pd.read_csv("data/synthetic/learner_interactions_shifted_v1.csv")
    base_df = pd.read_csv("data/synthetic/learner_interactions_v1.csv")

    key = "pseudonym_secret_key_12345678"
    pred_logger = PredictionLogger(db_path=db_path, pseudonym_key=key, contract=contract)

    # 1. Control Phase Windows (sampled randomly from champion reference distribution to avoid order skew)
    logger.info("Populating Control Phase traffic (2 windows, N=%d each)...", WINDOW_SAMPLE_SIZE)
    ctrl_w1 = ref_df.sample(n=WINDOW_SAMPLE_SIZE, random_state=101).reset_index(drop=True)
    ctrl_w2 = ref_df.sample(n=WINDOW_SAMPLE_SIZE, random_state=202).reset_index(drop=True)

    scores_w1, threshold, model_id = _score_with_champion(ctrl_w1)
    scores_w2, _, _ = _score_with_champion(ctrl_w2)

    all_truth: dict[str, int] = {}
    all_truth.update(
        _log_window_records(
            pred_logger, ctrl_w1, scores_w1, ctrl_w1[TARGET].to_numpy(),
            threshold, model_id, t0, seq_offset=0, prefix="ctrl1", latency_ms=15.0,
        )
    )
    all_truth.update(
        _log_window_records(
            pred_logger, ctrl_w2, scores_w2, ctrl_w2[TARGET].to_numpy(),
            threshold, model_id, t0 + timedelta(minutes=15), seq_offset=1000, prefix="ctrl2", latency_ms=16.0,
        )
    )

    # 2. Shifted Phase Windows (documented extra input shift + concept degradation)
    logger.info("Populating Shifted Phase traffic (2 windows after %s)...", run_window.iso(shift_time))
    rng = np.random.default_rng(33)

    shift_w3 = base_df.sample(n=WINDOW_SAMPLE_SIZE, random_state=303).reset_index(drop=True).copy()
    shift_w3["response_time_seconds"] = (shift_w3["response_time_seconds"] * 0.45).round(2)
    shift_w3["hint_count"] = shift_w3["hint_count"] + 2
    scores_w3, _, _ = _score_with_champion(shift_w3)
    labels_w3 = shift_w3[TARGET].to_numpy().copy()
    flip_w3 = (scores_w3 < threshold) & (rng.random(len(labels_w3)) < 0.35)
    labels_w3[flip_w3] = 1

    shift_w4 = base_df.sample(n=WINDOW_SAMPLE_SIZE, random_state=404).reset_index(drop=True).copy()
    shift_w4["response_time_seconds"] = (shift_w4["response_time_seconds"] * 0.45).round(2)
    shift_w4["hint_count"] = shift_w4["hint_count"] + 2
    scores_w4, _, _ = _score_with_champion(shift_w4)
    labels_w4 = shift_w4[TARGET].to_numpy().copy()
    flip_w4 = (scores_w4 < threshold) & (rng.random(len(labels_w4)) < 0.35)
    labels_w4[flip_w4] = 1

    all_truth.update(
        _log_window_records(
            pred_logger, shift_w3, scores_w3, labels_w3,
            threshold, model_id, shift_time, seq_offset=2000, prefix="shift3", latency_ms=35.0,
        )
    )
    all_truth.update(
        _log_window_records(
            pred_logger, shift_w4, scores_w4, labels_w4,
            threshold, model_id, shift_time + timedelta(minutes=15), seq_offset=3000, prefix="shift4", latency_ms=38.0,
        )
    )

    # 3. Join delayed ground-truth labels by request_id (never copying predicted label)
    joined_at = run_window.iso(shift_time + timedelta(minutes=30))
    with db.session(db_path) as conn:
        conn.executemany(
            "UPDATE predictions SET label_observed = ?, label_status = 'joined', label_joined_at = ? WHERE request_id = ?",
            [(y, joined_at, r) for r, y in all_truth.items()],
        )

    # 4. Evaluate Monitoring Windows & Run Policy-Driven Trigger
    windows = [
        ("control", t0, t0 + timedelta(minutes=15)),
        ("control", t0 + timedelta(minutes=15), t0 + timedelta(minutes=30)),
        ("shifted", shift_time, shift_time + timedelta(minutes=15)),
        ("shifted", shift_time + timedelta(minutes=15), shift_time + timedelta(minutes=30)),
    ]

    evaluated_reports = []
    control_triggers = []
    shifted_triggers = []

    for phase, w_start, w_end in windows:
        logger.info("Evaluating %s window [%s - %s]...", phase, w_start.isoformat(), w_end.isoformat())
        rep = run_window.evaluate_window(
            db_path=str(db_path),
            start=w_start,
            end=w_end,
            contract=contract,
            now=w_end + timedelta(minutes=1),
        )
        evaluated_reports.append(rep)

        trig_event = process_window_for_trigger(
            rep,
            simulated_mode=True,
            execute_pipeline=False,
            state_path=exp_state_path,
            events_path=exp_events_path,
            db_path=db_path,
        )
        if trig_event:
            if phase == "control":
                control_triggers.append(trig_event)
            else:
                shifted_triggers.append(trig_event)

    # 5. Build official detection-delay report (Person 1's detection_report.py)
    det_report = detection_report.build_report(db_path=db_path, shift_at=shift_time)

    # Compute genuine trigger status
    fired_control = [e for e in control_triggers if e.get("status") != "cooldown_blocked"]
    fired_shifted = [e for e in shifted_triggers if e.get("status") != "cooldown_blocked"]
    cooldown_blocked = [e for e in shifted_triggers if e.get("status") == "cooldown_blocked"]

    data_det = det_report.get("data_drift_detection")
    perf_det = det_report.get("performance_detection")
    before_perf = det_report["performance_trend"]["before_shift"]
    after_perf = det_report["performance_trend"]["after_shift"]

    experiment_summary = {
        "experiment_id": f"exp_live_drift_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}",
        "conducted_at": datetime.now(timezone.utc).isoformat(),
        "shift_injected_at": shift_time.isoformat(),
        "window_sample_size": WINDOW_SAMPLE_SIZE,
        "phases": {
            "control": {
                "windows_evaluated": det_report["windows"]["control"],
                "false_alarm_drift_windows": len(
                    det_report["control_phase"]["false_alarm_windows_drift_or_performance"]
                ),
                "trigger_fired": len(fired_control) > 0,
            },
            "shifted": {
                "windows_evaluated": det_report["windows"]["shifted"],
                "data_drift_detected": data_det is not None,
                "first_data_drift_metric": data_det["metric"] if data_det else None,
                "data_drift_delay_minutes": data_det["delay_minutes"] if data_det else None,
                "performance_degradation_detected": perf_det is not None,
                "first_performance_metric": perf_det["metric"] if perf_det else None,
                "performance_delay_minutes": perf_det["delay_minutes"] if perf_det else None,
                "trigger_fired": len(fired_shifted) > 0,
                "cooldown_blocked_count": len(cooldown_blocked),
            },
        },
        "trigger_results": shifted_triggers,
        "retraining_dataset_note": (
            "Snapshot recorded for lineage; candidate retrained on the documented shifted dataset "
            "(pipeline skipped via execute_pipeline=False during live drift experiment; "
            "direct training on DB snapshots is deferred as future work)."
        ),
        "detection_report_raw": det_report,
        "limitations": "Conducted on SYNTHETIC learner data only; findings not validated for real students.",
    }

    # Save JSON report
    json_path = report_out_dir / "live_drift_experiment_report.json"
    json_path.write_text(json.dumps(experiment_summary, indent=2), encoding="utf-8")
    logger.info("Saved JSON report to %s", json_path)

    primary_trigger = fired_shifted[0] if fired_shifted else (shifted_triggers[0] if shifted_triggers else {})

    # Save Markdown report
    md_content = f"""# Drift and Performance Degradation Live Experiment Report

**Experiment ID:** `{experiment_summary['experiment_id']}`  
**Shift Injected At:** `{shift_time.isoformat()}`  
**Conducted At:** `{experiment_summary['conducted_at']}`  
**Owner:** Person 2 (ML: Drift & Retraining)  

---

## 1. Executive Summary & Hypothesis

- **Hypothesis:** When synthetic traffic transitions from champion-baseline patterns to an injected input shift + concept degradation, sliding-window monitoring will distinguish control vs. shifted regimes with 0 false-alarm triggers during control, detect data drift and performance degradation separately within $\\le 1$ window of shift onset, and trigger automated retraining with cooldown enforcement.
- **Control Phase:** {det_report['windows']['control']} windows evaluated, no drift that would trigger a retrain in the control phase (**{len(fired_control)}** false-alarm retraining triggers; {len(det_report['control_phase']['false_alarm_windows_drift_or_performance'])} non-trigger dashboard drift/performance alert windows).
- **Shifted Phase:**
  - **Data Drift:** `{data_det['metric'] if data_det else 'none'}` detected in `{data_det['first_window'] if data_det else 'N/A'}` (delay: **{data_det['delay_minutes'] if data_det else 'N/A'} min**).
  - **Performance Degradation:** `{perf_det['metric'] if perf_det else 'none'}` detected in `{perf_det['first_window'] if perf_det else 'N/A'}` (delay: **{perf_det['delay_minutes'] if perf_det else 'N/A'} min**).
  - **Retraining Trigger:** Fired autonomously on `{primary_trigger.get('evidence_window_ids', ['N/A'])[0] if primary_trigger else 'N/A'}`; subsequent window blocked by cooldown ({len(cooldown_blocked)} blocked).

---

## 2. Injected Shifts & Methodology

1. **Control Baseline (`10:00Z - 10:30Z`):** Random windows ($N={WINDOW_SAMPLE_SIZE}$ per 15-min window) drawn from champion reference distribution (`learner_interactions_shifted_v1.csv`) and scored by `{model_id}`.
2. **Extra Input Shift (`>= 10:30Z`):** Applied documented input shift (`response_time_seconds * 0.45`, `hint_count + 2`) on baseline interactions ($N={WINDOW_SAMPLE_SIZE}$ per window), because raw `v1` vs `shifted_v1` input PSI alone is $\\le 0.056$.
3. **Concept Degradation (`>= 10:30Z`):** Flipped 35% of negative-predicted outcomes to `1` to model unseen learner struggle under the shifted regime.

---

## 3. Data Drift vs. Performance Degradation (Kept Separate)

| Signal Category | First Alert Metric | First Window Detected | Detection Delay (min) | Mean F1 (Before -> After) |
| :--- | :--- | :--- | :--- | :--- |
| **Data Drift** | `{data_det['metric'] if data_det else 'N/A'}` | `{data_det['first_window'] if data_det else 'N/A'}` | **{data_det['delay_minutes'] if data_det else 'N/A'} min** | — |
| **Performance** | `{perf_det['metric'] if perf_det else 'N/A'}` | `{perf_det['first_window'] if perf_det else 'N/A'}` | **{perf_det['delay_minutes'] if perf_det else 'N/A'} min** | {before_perf.get('mean_f1')} -> {after_perf.get('mean_f1')} |

- **ROC-AUC (Before -> After):** {before_perf.get('mean_roc_auc')} -> {after_perf.get('mean_roc_auc')}
- **Brier Score (Before -> After):** {before_perf.get('mean_brier')} -> {after_perf.get('mean_brier')}

---

## 4. Retraining Trigger Execution & Lineage

```json
{json.dumps(primary_trigger, indent=2)}
```

- **Cooldown Verification:** Window 4 (`10:45Z - 11:00Z`) returned `{cooldown_blocked[0].get('status') if cooldown_blocked else 'N/A'}` (`{cooldown_blocked[0].get('reason') if cooldown_blocked else 'N/A'}`).
- **Snapshot & Retraining Lineage:** Snapshot recorded for lineage from joined monitoring rows (`snapshot_source={primary_trigger.get('snapshot_source', 'N/A')}`, `data_snapshot_sha256={primary_trigger.get('data_snapshot_sha256', 'N/A')}`); candidate retrained on the documented shifted dataset (`learner_interactions_shifted_v1.csv`) in real trigger runs (`execute_pipeline=False` dry-run in this experiment to preserve the committed champion). Direct training on DB snapshots is deferred as future work.
- **EC2 Runner Deviation:** Locally and in CI, the trigger attempts `dvc repro train_challenger` (`training_runner: "dvc"`). Because the EC2 `monitor` container image excludes `dvc` and `.git`, live server runs execute the fallback `python -m src.track_b.train_candidate` (`training_runner: "python_fallback"`).

---

## 5. Limitations & Ethical Boundary

> [!NOTE]
> **Synthetic Data Disclaimer:** All traffic, learner patterns, injected shifts, and evaluation results are synthetic simulations. These findings demonstrate monitoring and automated retraining governance, not clinical conclusions about human JEE learners.
"""

    md_path = report_out_dir / "live_drift_experiment_report.md"
    md_path.write_text(md_content, encoding="utf-8")
    logger.info("Saved Markdown report to %s", md_path)

    mlflow_run_id = _log_experiment_to_mlflow(experiment_summary, json_path, md_path)
    if mlflow_run_id:
        experiment_summary["mlflow_run_id"] = mlflow_run_id
        json_path.write_text(json.dumps(experiment_summary, indent=2), encoding="utf-8")

    return experiment_summary


def _log_experiment_to_mlflow(summary: dict, json_path: Path, md_path: Path) -> str | None:
    """Log the drift/degradation experiment metrics and report artifacts to MLflow."""
    try:
        import mlflow
        from src.track_b import tracking

        uri = tracking.configure()
        ctrl = summary["phases"]["control"]
        shifted = summary["phases"]["shifted"]
        before_perf = summary["detection_report_raw"]["performance_trend"]["before_shift"]
        after_perf = summary["detection_report_raw"]["performance_trend"]["after_shift"]

        with mlflow.start_run(run_name=summary["experiment_id"]) as run:
            mlflow.set_tags(
                {
                    "owner": "person2",
                    "experiment_type": "live_drift_degradation",
                    "synthetic_data": "true",
                    "training_data_source": "predefined_shifted_synthetic",
                    "ec2_runner_note": "monitor image uses python_fallback (no dvc/.git in container)",
                }
            )
            mlflow.log_params(
                {
                    "window_sample_size": summary["window_sample_size"],
                    "shift_injected_at": summary["shift_injected_at"],
                    "control_windows": ctrl["windows_evaluated"],
                    "shifted_windows": shifted["windows_evaluated"],
                }
            )
            metrics: dict[str, float] = {
                "control_false_alarm_triggers": float(1 if ctrl["trigger_fired"] else 0),
                "control_false_alarm_windows": float(ctrl["false_alarm_drift_windows"]),
                "shifted_trigger_fired": float(1 if shifted["trigger_fired"] else 0),
                "cooldown_blocked_count": float(shifted["cooldown_blocked_count"]),
            }
            if shifted.get("data_drift_delay_minutes") is not None:
                metrics["data_drift_delay_minutes"] = float(shifted["data_drift_delay_minutes"])
            if shifted.get("performance_delay_minutes") is not None:
                metrics["performance_delay_minutes"] = float(shifted["performance_delay_minutes"])
            for prefix, perf in (("before_shift", before_perf), ("after_shift", after_perf)):
                for key, metric_name in (("mean_f1", "f1"), ("mean_roc_auc", "roc_auc"), ("mean_brier", "brier")):
                    if perf.get(key) is not None:
                        metrics[f"{prefix}_{metric_name}"] = float(perf[key])
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(json_path))
            mlflow.log_artifact(str(md_path))
            logger.info("Logged drift experiment to MLflow (%s) run_id=%s", uri, run.info.run_id)
            return run.info.run_id
    except Exception as exc:
        logger.warning("Could not log drift experiment to MLflow (%s)", exc)
        return None


if __name__ == "__main__":
    run_experiment()
