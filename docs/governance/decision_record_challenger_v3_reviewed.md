# Decision record: challenger learner-difficulty v3

Review date: 28 November 2026 evidence | Governance review

Status: Reviewed — decision confirmed; review timestamp/signature to be entered at formal sign-off.

Scope notice: Synthetic learners and simulated traffic only. Nothing in this record is evidence about real students.

## 1. Decision

## 2. Challenger creation and lineage

The Day 4 AWS experiment ran on 28 Nov 2026 from 18:34 to 18:51 UTC using synthetic learners and simulated traffic.

A feature shift was injected at 18:44:56 UTC: response_time_seconds multiplied by 0.45 and hint_count increased by 2.

The retraining trigger fired on window w-20261128T1844Z-2m (trigger trig_20261128_184600_8d3892). Training was automatic, not manually invoked.

Training completed through python_fallback using src.track_b.train_candidate, exit code 0. The candidate was registered as MLflow version 3.

The trigger event records the monitoring snapshot SHA-256 for lineage. The actual training dataset remained data/synthetic/learner_interactions_shifted_v1.csv, with seed 20261015. The snapshot was not used as training input.

The challenger card records git commit d57cdab188a4fd9662a46014bc381bd4659022e0, dataset/config hashes, 19,737 training rows and 560 learners.

Evidence: reports/monitoring/day4_live/README.md, trigger_events.jsonl and challenger_model_card.json; docs/governance/drift_and_retraining.md.

## 3. Gate v2 evaluation

Both models were evaluated on identical rows; row fingerprints matched. The reported metrics were identical:

The challenger reproduced the champion because the trigger used the same deterministic training script, committed shifted synthetic training dataset and seed. The monitoring snapshot was retained for lineage only. The rejection is consistent with the pre-established promotion gate: a candidate without demonstrated improvement is not promoted.

Decision evidence: reports/track_b/promotion_decision_v2.json; MLflow run 723513f7fa444556b373580564bb4886.

## 4. Registry changes and audit trail

The initial registration of v3 under challenger at 18:51 UTC is evidenced by the trigger event and Day 4 run record. The remaining registry actions are recorded in reports/track_b/registry_alias_history.json:

Production remained on v2 after the gate decision. The rollback drill was temporary and restored v2.

## 5. Rollback drill

The live app followed the production alias without rebuild or restart. Predictions at 19:12:43, 19:15:15 and 19:15:28 UTC were served by v1; predictions at 19:17:30 and 19:17:44 UTC were served by v2. The app container remained up throughout. Production was restored to v2.

Evidence: reports/monitoring/day4_live/README.md, Rollback drill section; reports/track_b/registry_alias_history.json.

## 6. Governance review and decision

Governance qualification: this review confirms the rejection and the decision to retain v2. It does not approve promotion of v3. Any future challenger must be evaluated under the applicable gate and approval process.

## Referenced evidence

reports/monitoring/day4_live/README.md

reports/monitoring/day4_live/trigger_events.jsonl

reports/monitoring/day4_live/challenger_model_card.json (MLflow v3)

models/track_b/candidate/model_card.json (champion v2)

reports/track_b/promotion_decision_v2.json

reports/track_b/registry_alias_history.json

docs/governance/drift_and_retraining.md

configs/track_b/promotion_gate_v2.yaml

Governance Lead sign-off: __________________________________    Date/time (UTC): ________________________



| --- | --- |

| Item | Finding |

| Model | learner-difficulty (MLflow registry on EC2) |

| Champion | MLflow version 2; model ID candidate_hgb_shifted_v2; production alias |

| Challenger | MLflow version 3; same model ID candidate_hgb_shifted_v2; challenger/rejected_candidate aliases |

| Gate | promotion_gate_v2; configuration frozen in commit acd93c0 on 26 Nov 2026 |

| Gate result | REJECT_CHALLENGER_RETAIN_CHAMPION |

| Outcome | No promotion. production remains on v2; v3 is tagged rejected_candidate. |

| Approval | No production-alias promotion occurred. The gate decision is rejection, so no promotion approval was exercised. |





| --- | --- | --- | --- |

| Dataset | Rows | Champion v2 (F1 / ROC-AUC / Brier) | Challenger v3 (F1 / ROC-AUC / Brier) |

| original_test (fixed) | 8,697 | 0.7073 / 0.9351 / 0.0968 | 0.7073 / 0.9351 / 0.0968 |

| shifted_test (fixed) | 8,500 | 0.6828 / 0.9269 / 0.1056 | 0.6828 / 0.9269 / 0.1056 |

| live_window | 2,242 | 0.6649 / 0.9190 / 0.1155 | 0.6649 / 0.9190 / 0.1155 |





| --- | --- | --- |

| Criterion | Result | Interpretation |

| improvement_over_champion | FAIL | F1 gain 0.0; required gain ≥ 0.01. Challenger identical to champion. |

| reproducibility | FAIL | Seed is present in model card but absent from MLflow run parameters. |

| gate_integrity | FAIL — automated check unavailable | Container lacked git. Host-side verification found gate hash 5c70583c…d1ec27 unchanged since commit acd93c0, before challenger training. |

| Other quality/operational/data-validity criteria | PASS | Minimum quality, regression/calibration tolerances, live-window quality, latency, model size, data validity and identical evaluation rows passed. |





| --- | --- | --- | --- | --- |

| Time (UTC) | Action | Alias | Change | Actor / reason |

| 18:51 | Register | challenger | → v3 | Retraining trigger; trigger trig_20261128_184600_8d3892 (trigger event evidence) |

| 19:07:26 | Reject | rejected_candidate | → v3 | Person 1; gate decision REJECT_CHALLENGER_RETAIN_CHAMPION |

| 19:10:34 | Rollback drill | production | v2 → v1 | Person 1; rollback drill |

| 19:16:01 | Restore | production | v1 → v2 | Person 1; restore champion |





| --- | --- |

| Field | Reviewed value |

| Reviewed by | Governance Lead (Person 4) |

| Reviewed at (UTC) | To be entered at formal sign-off |

| Decision confirmed | Yes — REJECT_CHALLENGER_RETAIN_CHAMPION |

| Rationale | The challenger did not demonstrate improvement over the production champion: all reported evaluation metrics were identical and the required F1 gain was 0.0. Retaining v2 and rejecting v3 is therefore the correct outcome under the pre-established gate. |

| Follow-ups accepted | 1) Log the training seed as an MLflow run parameter. 2) Make gate-integrity verification executable in the evaluation environment or provide a documented host-side verification step. 3) Evaluate a future retraining design that consumes an appropriately validated monitoring snapshot or a newly generated training dataset; do not represent the current run as snapshot-trained. |
