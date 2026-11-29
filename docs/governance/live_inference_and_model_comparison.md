# Governance section: Live Inference and Model Comparison (Person 3)

Input to the governance record (lead: Person 4). It covers the parts of §4.5 that come from the
Day 1 model gate, live inference in the app, Promotion Gate v2, Champion vs Challenger comparison,
and MLflow registry alias governance (Foundation: Live Inference & Graded Topic 6: Model
Comparison). Everything here describes **synthetic** learners and simulated traffic; nothing is
evidence about real students.

Sources of truth: `docs/monitoring/model_gate_decision.md` (Model Gate Outcome C),
`configs/track_b/promotion_gate_v2.yaml` (frozen Gate v2 thresholds, commit `acd93c0`),
`src/learner/progress_model.py` (versioned serving & fallback), `src/track_b/model_comparison.py`
(3-dataset comparison & Gate v2 evaluator), `src/track_b/registry_ops.py` (approval-gated alias
changes & rollback), `reports/track_b/model_comparison_v2.json`,
`reports/track_b/promotion_decision_v2.json`, and `reports/track_b/registry_alias_history.json`.

---

## 1. Model Gate Outcome (Honest Model Identity)

- **Outcome:** **Outcome C** — repo-wide, branch-wide (22 refs), git-history, dependency, DVC, and
  MLflow searches confirmed that no Phase 1 XGBoost artefact, training script, or dependency exists.
- **Champion:** Track B `candidate_hgb_shifted_v2` (`HistGradientBoostingClassifier`, MLflow model
  `learner-difficulty` v2, alias `production`, decision threshold `0.70` with Easy-difficulty
  boundary guard).
- **Runtime version lock:** Pinned strictly to **`scikit-learn==1.7.2`** across
  `requirements.txt`, `requirements-ci.txt`, and `requirements-app.txt` (loading the pickled
  `HistGradientBoostingClassifier` under `1.9.1` fails with `ModuleNotFoundError: No module named '_loss'`).
- **Naming rule:** Track B is never renamed as "the Phase 1 XGBoost model". Every model card,
  comparison report, decision record, and UI surface carries the synthetic-data limitation notice.

---

## 2. Live Inference Contract, Fallback, and Outage Behaviour

- **Feature order enforcement:** `ProgressModel` checks `model.feature_names_in_` directly against
  the active monitoring contract (`configs/monitoring/contracts/track_b_difficulty_v1.yaml`) at load
  time and raises `FeatureContractMismatchError` loudly on mismatch.
- **Runtime contract safety:** If an incoming prediction request violates the active contract
  (e.g., during a contract switch), `predict()` catches `PredictionRecordError`, logs a structured
  `prediction_contract_error` event, and returns a deterministic rule-based fallback
  (`model_name="rule_fallback"`, `model_version="fallback-v1"`, `fallback=True`, `status="fallback"`).
- **MLflow outage resilience:**
  - `ProgressModel` uses fail-fast HTTP timeouts (`MLFLOW_HTTP_REQUEST_TIMEOUT=3`,
    `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0`) and runs TTL alias refreshes in a background thread so
    practice submissions never stall during an MLflow outage.
  - If an MLflow refresh fails while a promoted MLflow model is already loaded, the app **keeps
    serving the cached MLflow model** instead of downgrading to a local file or rule fallback.
  - If MLflow is unavailable at cold start, the app falls back to the mounted local joblib file
    with `registry_alias=None` (so monitoring can distinguish local fallback from registry models),
    and to `rule_fallback` if the local file is also missing or inference exceeds `timeout_ms`
    (500 ms).
- **Topic tagging:** `src/learner/topic_tagger.py` maps JEE Chemistry questions onto the 22 Track B
  Chemistry topics (`178/215` = `82.79%` coverage across `20/22` topics; untagged image-only
  questions are reported honestly as `"unknown"` rather than inflating a real chapter).
- **Leakage and sequence integrity:** Pre-submission features are built strictly from prior
  attempts, using unbounded `SQLiteAttemptStore.count_for_learner()` so `learner_seq` never caps at
  500. Predictions are logged only after the attempt is persisted so failed saves never create
  duplicate sequence numbers.

---

## 3. Promotion Gate v2 Threshold Provenance & Server Decision

`configs/track_b/promotion_gate_v2.yaml` was frozen in commit `acd93c0` (26 Nov 2026) — **two days
before** the automated retraining trigger trained challenger v3 on EC2 (28 Nov 2026, 18:51 UTC).
All v1 thresholds (`minimum_predictive_quality >= 0.55`, `improvement_over_champion >= 0.01`,
`max_f1_drop <= 0.05`, `max_roc_auc_drop <= 0.03`) were preserved without loosening, and extended
with Brier calibration (`<= 0.02`), operational budgets (`p95 <= 50 ms`, `size <= 25 MB`),
`live_window` non-inferiority (`min_labelled_rows >= 50`, else `INCONCLUSIVE`), identical-row
fingerprint verification, `gate_integrity`, and mandatory human approval.

**Server comparison (28 Nov 2026, 19:06 UTC, MLflow run `723513f7fa444556b373580564bb4886`):**

| Dataset | Rows | Champion v2 (F1 / ROC-AUC / Brier) | Challenger v3 (F1 / ROC-AUC / Brier) | Delta F1 |
|---|---:|---:|---:|---:|
| `original_test` (fixed) | 8,697 | 0.7073 / 0.9351 / 0.0968 | 0.7073 / 0.9351 / 0.0968 | 0.0000 |
| `shifted_test` (fixed) | 8,500 | 0.6828 / 0.9269 / 0.1056 | 0.6828 / 0.9269 / 0.1056 | 0.0000 |
| `live_window` (Day 4 labelled) | 2,242 | 0.6649 / 0.9190 / 0.1155 | 0.6649 / 0.9190 / 0.1155 | 0.0000 |

- **Operational metrics (v3):** `p95 latency = 3.004 ms` (`<= 50 ms`), `model_size = 0.2858 MB` (`<= 25 MB`).
- **Gate v2 decision:** **`REJECT_CHALLENGER_RETAIN_CHAMPION`** (`improvement_over_champion` gain
  `0.0 < 0.01`; `reproducibility` missing `seed` in MLflow tags; `gate_integrity` could not run
  `git` inside the slim runtime container — host-verified unchanged since `acd93c0`).
- **Registry action:** Challenger v3 was tagged `rejected_candidate`; `production` remained on v2.

---

## 4. Approval Flow and Rollback Procedure

- **Approval gate (`src/track_b/registry_ops.py promote`):** Refuses to move `production` unless
  Gate v2 returned `PROMOTE_CHALLENGER_PENDING_APPROVAL`, the target MLflow version exists, and a
  human approval JSON (`approval_id`, `approved_by`, `approved_at`, `challenger_version`,
  `rationale`, optional `gate_decision_sha256`) is provided. Moves `production` first and archives
  the previous champion (`archived`) only after promotion succeeds.
- **Rollback (`src/track_b/registry_ops.py rollback`):** Moves `production` back to the specified
  version (or `archived` alias), refuses duplicate rollbacks when already on the target version,
  and appends an audit record to `reports/track_b/registry_alias_history.json`.
- **Verified on EC2 (28 Nov 2026, 19:10–19:17 UTC):** `production` was rolled back `v2 → v1`
  (19:10:34 UTC) and restored `v1 → v2` (19:16:01 UTC). Live predictions logged by the running
  `app` container switched to `model_version = 1` (19:12–19:15 UTC) and back to `model_version = 2`
  (19:17 UTC) with **zero container rebuild or restart**.

---

## 5. Roles

| Responsibility | Owner |
|---|---|
| Day 1 model gate, topic tagging, `ProgressModel` wrapper, live inference hook, Gate v2, Champion vs Challenger comparison, registry alias ops & rollback | Person 3 |
| Prediction log, label joining, monitoring job, server deployment | Person 1 |
| Drift thresholds, drift experiment, automated retraining trigger | Person 2 |
| Admin dashboard, model cards, approval sign-off & governance pack assembly | Person 4 |

---

## 6. Known Limitations

- **Synthetic data only:** Both champion v2 and challenger v3 were trained and compared on synthetic
  learner interactions; metrics do not measure efficacy on real JEE students.
- **Challenger retraining dataset:** Person 2's automated trigger retrains on
  `learner_interactions_shifted_v1.csv` with the same seed (`20261015`), producing a challenger
  identical to v2 — correctly rejected by Gate v2 (`improvement_over_champion = 0.0`).
- **Container `git` binary & MLflow `seed` tag:** Inside the slim Docker image, `gate_integrity`
  cannot invoke `git` directly (host git history verified `acd93c0` precedes v3 training), and
  `register_mlflow.py` does not yet log `seed` to MLflow run params/tags. Both are tracked as
  follow-ups in `docs/governance/decision_record_challenger_v3.md`.
