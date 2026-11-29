# Decision record: challenger `learner-difficulty` v3 (28 Nov 2026)

**Status: DRAFT, awaiting review and signature by Person 4 (Governance lead).**
Prepared by Person 1 from the server records. Nothing below is signed until §6 is filled in by
Person 4 and committed under their own name.

Synthetic learners and simulated traffic only. Nothing here is evidence about real students.

## 1. Decision

| | |
|---|---|
| Model | `learner-difficulty` (MLflow registry on the EC2 server) |
| Champion | v2, `candidate_hgb_shifted_v2`, alias `production` |
| Challenger | v3, trained automatically by the retraining trigger, aliases `challenger`, `rejected_candidate` |
| Gate | `promotion_gate_v2` (`configs/track_b/promotion_gate_v2.yaml`, frozen in commit `acd93c0`, 26 Nov 2026) |
| Gate result | **`REJECT_CHALLENGER_RETAIN_CHAMPION`** |
| Outcome | **No promotion.** `production` stays on v2. v3 is tagged `rejected_candidate`. |
| Human approval needed? | No alias promotion took place, so no promotion approval is required. This record confirms that the governance owner has reviewed the rejection. |

## 2. How the challenger came to exist

1. Day 4 drift experiment on the server (28 Nov, 18:34–18:51 UTC): control traffic, then a shift
   injected at 18:44:56 (`response_time_seconds × 0.45`, `hint_count + 2`).
2. The retraining trigger fired automatically on window `w-20261128T1844Z-2m` (trigger
   `trig_20261128_184600_8d3892`). No one ran training by hand.
3. Training: `python_fallback` (`src.track_b.train_candidate`), exit 0. Registered as MLflow v3 with
   lineage tags (`trigger_id`, `snapshot_sha256 8d1da492…`, `evidence_window_ids`). Model card:
   `git_commit d57cdab`, `seed 20261015`.

Evidence: `reports/monitoring/day4_live/` (README, `trigger_events.jsonl`, `challenger_model_card.json`).

## 3. Gate v2 evaluation

Run on the server, 28 Nov 19:06 UTC, MLflow run `723513f7fa444556b373580564bb4886`. Both models
were scored on identical rows (row fingerprints match).

| Dataset | Rows | Champion v2 F1 / ROC-AUC / Brier | Challenger v3 F1 / ROC-AUC / Brier |
|---|---|---|---|
| original_test (fixed) | 8,697 | 0.7073 / 0.9351 / 0.0968 | 0.7073 / 0.9351 / 0.0968 |
| shifted_test (fixed) | 8,500 | 0.6828 / 0.9269 / 0.1056 | 0.6828 / 0.9269 / 0.1056 |
| live_window (Day 4 labelled rows) | 2,242 | 0.6649 / 0.9190 / 0.1155 | 0.6649 / 0.9190 / 0.1155 |

| Criterion | Result | Note |
|---|---|---|
| `improvement_over_champion` (F1 gain ≥ 0.01 on shifted_test) | **FAIL** | Gain 0.0: the challenger is identical to the champion |
| `minimum_predictive_quality`, `regression_tolerance`, `calibration_tolerance`, `live_window_quality`, latency, model size, data validity, identical rows | PASS | |
| `reproducibility` | FAIL | Seed is in the model card but not logged to MLflow by `register_mlflow.py`; follow-up for Person 2 |
| `gate_integrity` | FAIL (could not run) | The check needs `git`, which the image lacks. Verified on the host: the gate file used (sha256 `5c70583c…ec27`) is unchanged since `acd93c0` (26 Nov), before the challenger was trained (28 Nov 18:51 UTC) |

**Why the challenger is identical:** the trigger retrains with the same deterministic script, the
same committed training data (`learner_interactions_shifted_v1.csv`) and the same seed. The
monitoring snapshot is recorded for lineage but, by Person 2's documented design, not used for
training (`docs/governance/drift_and_retraining.md`). The rejection is the gate working as
intended: a challenger that is not better is not promoted.

Decision file: `reports/track_b/promotion_decision_v2.json`
(sha256 `1ce4c502c01e7319133747d8f01fd6a10e4ceadc768c87d15586f170b628c0b9`).

## 4. Registry changes (audit trail)

From `reports/track_b/registry_alias_history.json`:

| Time (UTC) | Action | Alias | From → To | By | Reason |
|---|---|---|---|---|---|
| 18:51 (trigger) | register | `challenger` | → v3 | retraining trigger | `trig_20261128_184600_8d3892` |
| 19:07:26 | reject | `rejected_candidate` | → v3 | Person 1 (ran `registry_ops reject`) | Gate v2: `REJECT_CHALLENGER_RETAIN_CHAMPION` |
| 19:10:34 | rollback | `production` | v2 → v1 | person1 | Rollback drill |
| 19:16:01 | rollback | `production` | v1 → v2 | person1 | Rollback drill: restore champion |

## 5. Rollback drill

The live app followed the alias without a rebuild or restart: practice answers at 19:12–19:15 were
served by v1, and at 19:17 by v2 (`app` container up throughout). See
`reports/monitoring/day4_live/README.md`, "Rollback drill".

## 6. Review and signature (Person 4 to complete)

| Field | Value |
|---|---|
| Reviewed by | _(name, role)_ |
| Reviewed at (UTC) | _(timestamp)_ |
| Decision confirmed | _(yes / no; if no, what happens next)_ |
| Rationale | _(one or two sentences in your own words)_ |
| Follow-ups accepted | _(e.g. log seed to MLflow; add `git` or a host-side gate-integrity check; train challengers on the monitoring snapshot)_ |

Person 4: please check §1–§5 against the evidence files, fill in this table, and commit under your
own name. Also update `decision_record_challenger_v3.json` (`reviewed_by`, `reviewed_at_utc`,
`decision_confirmed`, `rationale`).
