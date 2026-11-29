"""Backfill the Day 4 experiment into Prometheus so Grafana shows it at its real time.

During the Day 4 drift experiment (28 Nov 2026, 18:34–18:57 UTC) the dashboard adapter deployed at the
time could not read the monitoring database, so Prometheus recorded placeholder values (0, -1, NaN)
for every database-backed panel. The monitoring database itself recorded everything correctly.

This script replays that database: for each 15-second step it reconstructs what the adapter would have
exported at that moment (latest evaluated window, alerts raised so far, predictions logged so far,
trigger lifecycle so far), using the adapter's own helper functions and value mappings, and writes
OpenMetrics text for ``promtool tsdb create-blocks-from openmetrics``.

Run inside the ``monitor`` container (it has the database and the trigger files):

    python scripts/backfill_day4_dashboard_metrics.py --out /tmp/day4_backfill.om

Procedure (delete the placeholders, import, restart Prometheus): ``docs/devops_runbook.md`` §11.10.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.dashboard_adapter.queries import (
    _derive_drift_status,
    _derive_performance_status,
    _extract_feature_drift,
)

DB = Path("/app/data/state/monitoring.sqlite3")
EVENTS = Path("/app/data/state/retraining/trigger_events.jsonl")
LABELS = 'instance="dashboard-adapter:9100",job="dashboard-adapter"'

STATUS = {"ok": 0, "alert": 1, "insufficient_data": 2}
EVAL_STATUS = {"ok": 0, "alert": 1, "insufficient_data": 2, "unavailable": -1}
ONE_HOT = {  # metric -> (label, event field, known values), as in src/dashboard_adapter/metrics.py
    "dashboard_last_trigger_outcome": ("status", "status", ("success", "partial_failure", "failed", "dry_run", "cooldown_blocked", "not_recorded")),
    "dashboard_last_training_status": ("status", "training_status", ("completed", "failed", "skipped_dry_run", "not_recorded")),
    "dashboard_last_training_runner": ("runner", "training_runner", ("dvc", "python_fallback", "not_recorded")),
    "dashboard_last_registration_status": ("status", "registration_status", ("succeeded", "failed", "unchanged_version", "skipped_dry_run", "not_recorded")),
    "dashboard_last_gate_status": ("status", "gate_status", ("pending_evaluation", "passed", "rejected", "failed", "not_recorded")),
    "dashboard_last_promotion_status": ("status", "promotion_status", ("promoted", "not_promoted", "blocked", "failed", "not_recorded")),
}

# Metrics whose placeholder values are replaced (database-backed, plus the trigger lifecycle panels that
# did not exist yet). Trigger counters recorded correctly that night are left as they are.
BACKFILLED = [
    "dashboard_model_predictions_total", "dashboard_monitoring_windows_total", "dashboard_monitoring_window_available",
    "dashboard_monitoring_window_status", "dashboard_latest_report_available", "dashboard_latest_p95_latency_ms",
    "dashboard_latest_fallback_rate", "dashboard_latest_mean_prediction_score", "dashboard_model_drift_score",
    "dashboard_drift_score_available", "dashboard_prediction_score_bin_count", "dashboard_drift_evaluation_status",
    "dashboard_feature_drift_psi", "dashboard_feature_drift_alert", "dashboard_performance_evaluation_status",
    "dashboard_latest_model_f1", "dashboard_latest_model_roc_auc", "dashboard_latest_model_brier",
    "dashboard_unacknowledged_alerts", "dashboard_active_alerts", *ONE_HOT,
    "dashboard_last_training_exit_code", "dashboard_production_alias_changed", "dashboard_last_mlflow_model_version",
]


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def num(v) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def clean(v) -> str:
    return "not_recorded" if v in (None, "") else str(v).strip().lower().replace(" ", "_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-28T18:30:00Z")
    ap.add_argument("--end", default="2026-11-28T19:05:00Z")
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    windows = [(ts(e), ts(we), s, json.loads(r)) for e, we, s, r in
               db.execute("SELECT evaluated_at, window_end, status, report FROM monitoring_windows")]
    alerts = [(ts(c), sev) for c, sev in db.execute("SELECT created_at, severity FROM alerts")]
    preds = sorted(ts(o) for (o,) in db.execute("SELECT occurred_at FROM predictions"))
    events = [json.loads(line) for line in EVENTS.read_text().splitlines() if line.strip()]
    # The trigger event is recorded at the end of the tick that evaluated its window.
    fired = {e["trigger_id"]: next(w[0] for w in windows if e["evidence_window_ids"][0] in json.dumps(w[3].get("window_id", "")))
             for e in events if e.get("evidence_window_ids")}

    series: dict[str, list[str]] = {m: [] for m in BACKFILLED}
    t, end = ts(a.start), ts(a.end)
    while t <= end:
        stamp = f"{t.timestamp():.3f}"

        def put(metric: str, value: float, labels: str = "") -> None:
            lab = LABELS + ("," + labels if labels else "")
            val = "NaN" if math.isnan(value) else repr(float(value))
            series[metric].append(f"{metric}{{{lab}}} {val} {stamp}")

        seen = [w for w in windows if w[0] <= t]
        latest = max(seen, key=lambda w: w[1]) if seen else None
        report = latest[3] if latest else {}
        put("dashboard_model_predictions_total", sum(1 for p in preds if p <= t))
        put("dashboard_monitoring_windows_total", len(seen))
        put("dashboard_monitoring_window_available", 1 if latest else 0)
        put("dashboard_monitoring_window_status", STATUS.get(latest[2], -1) if latest else -1)
        put("dashboard_latest_report_available", 1 if latest else 0)

        health = report.get("health") or {}
        dist = report.get("prediction_distribution") or {}
        put("dashboard_latest_p95_latency_ms", num(health.get("p95")))
        put("dashboard_latest_fallback_rate", num(health.get("fallback_rate")))
        put("dashboard_latest_mean_prediction_score", num(dist.get("mean_score")))
        psi = num(report.get("prediction_psi"))
        put("dashboard_model_drift_score", psi)
        put("dashboard_drift_score_available", 0 if math.isnan(psi) else 1)
        bins, counts = dist.get("score_bins") or [], dist.get("score_counts") or []
        for i, c in enumerate(counts):
            if i + 1 < len(bins) and not math.isnan(num(c)):
                put("dashboard_prediction_score_bin_count", num(c), f'bin="{bins[i]}-{bins[i + 1]}"')

        drift = report.get("drift")
        put("dashboard_drift_evaluation_status", EVAL_STATUS.get(_derive_drift_status(drift), -1))
        for item in _extract_feature_drift(drift):
            feat = str(item.get("metric") or item.get("feature") or "unknown")
            if not math.isnan(num(item.get("value"))):
                put("dashboard_feature_drift_psi", num(item.get("value")), f'feature="{feat}"')
            sev = str(item.get("severity", "")).lower()
            put("dashboard_feature_drift_alert", 1 if sev in ("warning", "critical", "alert") else 0, f'feature="{feat}"')
        perf = report.get("performance")
        put("dashboard_performance_evaluation_status", EVAL_STATUS.get(_derive_performance_status(perf, report.get("alerts")), -1))
        perf = perf if isinstance(perf, dict) else {}
        for k in ("f1", "roc_auc", "brier"):
            put(f"dashboard_latest_model_{k}", num(perf.get(k)))

        crit = sum(1 for c, s in alerts if c <= t and s == "critical")
        warn = sum(1 for c, s in alerts if c <= t and s == "warning")
        put("dashboard_unacknowledged_alerts", warn, 'severity="warning"')
        put("dashboard_unacknowledged_alerts", crit, 'severity="critical"')
        put("dashboard_active_alerts", warn + crit)

        done = [e for e in events if fired.get(e.get("trigger_id"), end + timedelta(days=1)) <= t]
        last = done[-1] if done else {}
        for metric, (label, field, known) in ONE_HOT.items():
            sel = clean(last.get(field))
            sel = "failed" if sel.startswith("failed:") else sel
            for v in sorted(set(known) | {sel}):
                put(metric, 1 if v == sel else 0, f'{label}="{v}"')
        put("dashboard_last_training_exit_code", num(last.get("training_exit_code")))
        chg = last.get("production_alias_changed")
        put("dashboard_production_alias_changed", float(chg) if isinstance(chg, bool) else math.nan)
        try:
            put("dashboard_last_mlflow_model_version", float(last.get("mlflow_model_version")))
        except (TypeError, ValueError):
            put("dashboard_last_mlflow_model_version", math.nan)
        t += timedelta(seconds=a.step)

    with a.out.open("w") as f:
        for metric, lines in series.items():
            if lines:
                f.write(f"# TYPE {metric} gauge\n")
                # OpenMetrics needs each series' samples together and in time order.
                for line in sorted(lines, key=lambda s: (s.split(" ")[0], float(s.rsplit(" ", 1)[1]))):
                    f.write(line + "\n")
        f.write("# EOF\n")
    n = sum(len(v) for v in series.values())
    print(f"wrote {n} samples for {sum(1 for v in series.values() if v)} metrics to {a.out}")


if __name__ == "__main__":
    main()
