# Governance pack: JEE Chemistry tutor, Phase 3

Graded topic 7 (Governance & Model Card). Lead: Person 4, with a section from every member. This
page is the index: each item points to the document or evidence that holds it.

**Release language:** a monitored, governed release candidate with an automated drift-to-retraining
loop demonstrated on **synthetic** traffic. Synthetic-data performance is not evidence about real
students.

## 1. Contents

| Plan item (§4.5) | Where |
|---|---|
| Model gate outcome | `docs/monitoring/model_gate_decision.md`: **Outcome C**, no Phase 1 XGBoost artefact exists; the champion is Track B `candidate_hgb_shifted_v2`, labelled synthetic everywhere |
| Model card per version | `model_cards.md` (v1, v2, v3) and the JSON cards it links |
| Approval / decision record per alias change | `decision_record_challenger_v3.md` / `.json` (gate v2 rejected v3; Person 4 review in `decision_record_challenger_v3_reviewed.md`, formal sign-off pending). No promotion happened, so no promotion approval was exercised |
| Audit trail: which version served which predictions | `logging_and_monitoring.md` §1 (query on the `predictions` table); alias history in `reports/track_b/registry_alias_history.json` |
| Retention and privacy | `logging_and_monitoring.md` §2–§4; `configs/monitoring/retention.yaml` |
| Rollback procedure | `docs/monitoring/model_comparison_and_registry.md` (`registry_ops rollback`); tested on the server 28 Nov (`reports/monitoring/day4_live/README.md`, "Rollback drill") |
| Drift thresholds and trigger policy | `drift_and_retraining.md`; `configs/monitoring/thresholds.yaml`, `configs/monitoring/retrain_trigger.yaml` |
| Promotion gate and comparison | `live_inference_and_model_comparison.md`; `configs/track_b/promotion_gate_v2.yaml` (frozen in `acd93c0`, 26 Nov) |
| Experiment report | `reports/drift/live_drift_experiment_report.md` |
| Operations | `docs/devops_runbook.md` §11–§13 |
| Dashboard | Grafana on the server (admin login, reachable only through an SSH tunnel); screenshots `final_grafana_pic.png`, `prometheus-targets-up.png` |

## 2. Roles (RACI per graded topic)

R = responsible, A = accountable, C = consulted, I = informed.

| Graded topic | Person 1 (MLOps: logging & monitoring) | Person 2 (ML: drift & retraining) | Person 3 (ML/backend: inference & comparison) | Person 4 (dashboard & governance) |
|---|---|---|---|---|
| 1. Model monitoring | **R/A** | C (reviewer) | I | I |
| 2. Logging | **R/A** | I | C (reviewer) | I |
| 3. Performance dashboard | C (reviewer) | I | I | **R/A** |
| 4. Drift / degradation experiment | C (ran it on the server) | **R/A** | C (reviewer) | I |
| 5. Retraining trigger | C (reviewer, wiring in the monitor) | **R/A** | I | I |
| 6. Model comparison | C (ran it on the server) | C (reviewer) | **R/A** | I |
| 7. Governance & model card | C (section) | C (section) | C (section) | **R/A** |
| Foundation: live inference | C (reviewer) | I | **R/A** | I |

## 3. Decision history

| Date (UTC) | Decision | Evidence |
|---|---|---|
| 14 Oct 2026 | Gate v1: v2 promoted over v1 | `reports/track_b/promotion_decision.json` |
| 26 Nov 2026 | Day 1 model gate: Outcome C | `docs/monitoring/model_gate_decision.md` |
| 26 Nov 2026 | Gate v2 thresholds frozen, before any Phase 3 challenger existed | commit `acd93c0` |
| 28 Nov 2026 18:51 | Trigger trained and registered challenger v3 automatically | `reports/monitoring/day4_live/trigger_events.jsonl` |
| 28 Nov 2026 19:06 | Gate v2: `REJECT_CHALLENGER_RETAIN_CHAMPION`; v3 tagged `rejected_candidate` | `reports/track_b/promotion_decision_v2.json`, MLflow run `723513f7…` |
| 28 Nov 2026 19:10–19:16 | Rollback drill: `production` 2 → 1 → 2; the live app followed without a restart | `reports/track_b/registry_alias_history.json` |

## 4. Known limitations

- **Synthetic data only**, and small live volume (a handful of test-account answers plus simulated
  traffic).
- **Threshold provenance:** drift, trigger and gate thresholds were chosen on synthetic data and
  committed before the experiment. Two trigger settings were adjusted after the 60-row false-alarm
  analysis and before the live run (#37: excluded features, 1,000-label minimum for the F1 rule), each
  with its reason in the config.
- **The challenger reproduces the champion**, because retraining uses the committed training data,
  not the monitoring snapshot (recorded for lineage only).
- **No concept shift in the experiment**, so performance degradation was not demonstrated live.
- **Gate integrity and reproducibility on the server:** the image has no `git`, so gate integrity is
  verified on the host; the seed was not logged to MLflow for v3 (fixed for future registrations).
- **Single host:** the database and its backups share one disk; the MLflow registry is backed up by
  hand after each change.
