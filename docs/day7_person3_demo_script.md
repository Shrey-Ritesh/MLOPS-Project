# Day 7 Demo Script & Handoff: Person 3 (ML/Backend: Live Inference & Model Comparison)

**Student Role:** Person 3 (ML/Backend — Live Inference & Model Comparison)  
**Topics Owned:** Foundation (*Live Inference in the App*) & Graded Topic 6 (*Model Comparison*) + Person 3 Governance Section (Topic 7)  
**Evidence Files:**
- `docs/monitoring/model_gate_decision.md` (Day 1 Model Gate Outcome C)
- `configs/track_b/promotion_gate_v2.yaml` (frozen Gate v2 thresholds, commit `acd93c0`)
- `reports/track_b/topic_tagging_coverage.json` (Chemistry topic tagging coverage: 178/215 = 82.79%)
- `reports/track_b/model_comparison_v2.json` (3-dataset comparison on EC2)
- `reports/track_b/promotion_decision_v2.json` (Gate v2 decision, MLflow run `723513f7fa444556b373580564bb4886`)
- `reports/track_b/registry_alias_history.json` (rejection + live rollback drill audit trail)
- `docs/governance/live_inference_and_model_comparison.md` (Topic 7 governance section)

---

## 1. Live Demonstration Script (Graded Topic 6 + Live Inference)

### Step 1: Honest Model Gate Identity & Live Inference Hook
1. **State Model Gate Outcome C:**
   > *"On Day 1 we audited every branch, commit, DVC stage, and requirements file and confirmed no Phase 1 XGBoost artefact exists (`docs/monitoring/model_gate_decision.md`). Following Outcome C, our live champion is Track B `candidate_hgb_shifted_v2` (`learner-difficulty@production`, `scikit-learn==1.7.2`), clearly labelled synthetic-only everywhere it appears."*
2. **Show Live Inference in the App (`My Progress` tab):**
   > *"In the Practice tab we capture `topic` (mapped to the 22 Track B Chemistry chapters with 82.79% coverage; untagged image-only questions log honestly as `unknown`), `selected_difficulty`, `hint_count`, and `response_time_seconds` strictly pre-submission. `ProgressModel` checks `feature_names_in_` loudly, serves with a 500 ms timeout and rule-based fallback, keeps the cached MLflow model during brief MLflow outages, and displays the versioned estimate with a short reason and synthetic-data notice in `My Progress` without touching the Chemistry Tutor tab."*

### Step 2: Three-Dataset Champion vs Challenger Table & Frozen Gate v2
1. **Show Threshold Provenance (`git log -1 configs/track_b/promotion_gate_v2.yaml`):**
   > *"Promotion Gate v2 was frozen in commit `acd93c0` on 26 Nov — two days before the retraining trigger produced challenger v3 on 28 Nov. No v1 threshold was loosened; we added Brier calibration, p95 latency and model-size budgets, identical-row fingerprint checks, live-window non-inferiority with explicit `INCONCLUSIVE` handling, and mandatory human approval."*
2. **Show the Live Server Comparison Table (`reports/track_b/model_comparison_v2.json`, MLflow run `723513f7fa444556b373580564bb4886`):**

   | Dataset | Rows | Champion v2 (F1 / ROC-AUC / Brier) | Challenger v3 (F1 / ROC-AUC / Brier) | Delta F1 |
   |---|---:|---:|---:|---:|
   | `original_test` | 8,697 | 0.7073 / 0.9351 / 0.0968 | 0.7073 / 0.9351 / 0.0968 | 0.0000 |
   | `shifted_test` | 8,500 | 0.6828 / 0.9269 / 0.1056 | 0.6828 / 0.9269 / 0.1056 | 0.0000 |
   | `live_window` | 2,242 | 0.6649 / 0.9190 / 0.1155 | 0.6649 / 0.9190 / 0.1155 | 0.0000 |

   > *"Both models were scored on identical rows (matching SHA-256 row fingerprints) with the exact same serving config (`threshold=0.70`, Easy boundary guard active). Challenger v3 achieved 0.0000 F1 gain over v2, so Gate v2 returned **`REJECT_CHALLENGER_RETAIN_CHAMPION`** — proving the gate blocks non-improving challengers."*

### Step 3: Approval-Gated Alias Ops & Zero-Rebuild Rollback
1. **Show `registry_ops.py` & `reports/track_b/registry_alias_history.json`:**
   > *"`registry_ops.py promote` refuses to move `production` without a passing Gate v2 decision AND a recorded human approval JSON, verifies the target version exists before mutating anything, and archives the old champion only after `production` moves. Because v3 failed Gate v2, `registry_ops.py reject` tagged v3 as `rejected_candidate` while leaving `production` on v2."*
2. **Show Live Rollback Evidence (No Rebuild / No Restart):**
   > *"In our Day 5 server rollback drill (`registry_alias_history.json`), we rolled `production` from `v2 → v1` (19:10:34 UTC) and back `v1 → v2` (19:16:01 UTC). Live predictions in `monitoring.sqlite3` switched to `model_version=1` at 19:12–19:15 UTC and back to `model_version=2` at 19:17 UTC with zero container rebuild or restart."*

---

## 2. Section 9 Handoff Table

| Prompt | Required Answer |
| :--- | :--- |
| **Which graded topic(s) did I own?** | **Foundation (Live Inference in the App)**, **Topic 6 (Model Comparison)**, and Person 3's section of **Topic 7 (Governance & Model Card)** — delivered in `src/learner/{progress_model,inference_hook,topic_tagger}.py`, `configs/track_b/promotion_gate_v2.yaml`, `src/track_b/{model_comparison,registry_ops}.py`, `docs/monitoring/{model_gate_decision,model_comparison_and_registry}.md`, and `docs/governance/live_inference_and_model_comparison.md`. |
| **What evidence shows it works?** | • MLflow comparison run `723513f7fa444556b373580564bb4886` + `reports/track_b/{model_comparison_v2,promotion_decision_v2,registry_alias_history}.json`<br>• EC2 live rollback drill (`production` v2 → v1 → v2 followed by live app without restart)<br>• Automated regression suite (`tests/test_live_inference.py`, `tests/test_model_comparison.py`) + `scikit-learn==1.7.2` zero-warning load check. |
| **What remains incomplete?** | • `git` is not installed in the slim Docker image, so `gate_integrity` must be verified on the host (or via a host-generated integrity file) when running inside Docker.<br>• `register_mlflow.py` does not yet log `seed` into MLflow run params/tags (caused the `reproducibility.seed` failure on v3).<br>• Person 4 sign-off on `docs/governance/decision_record_challenger_v3.md` is still pending. |
| **What could fail in production?** | • **MLflow server outage:** mitigated by fail-fast 3 s HTTP timeout, zero retries, non-blocking background alias refresh, and retaining the cached promoted MLflow model (falling back to local joblib or `rule_fallback` only on cold start).<br>• **Contract switch mismatch:** mitigated by `ProgressModel.predict()` catching `PredictionRecordError`, logging `prediction_contract_error`, and returning a safe rule-based fallback.<br>• **sklearn version drift:** mitigated by pinning `scikit-learn==1.7.2` in `requirements.txt`, `requirements-app.txt`, and `requirements-ci.txt`. |
| **Who owns the next step and by when?** | **Person 4** (review and sign `docs/governance/decision_record_challenger_v3.md` and assemble final governance pack) by Day 6/7; **Person 2** (log `seed` in MLflow challenger registration and optionally train challengers on monitoring snapshots) for post-release iteration. |

---

> **Release Language:** This deliverable is part of a **monitored, governed release candidate with an automated drift-to-retraining loop demonstrated on synthetic traffic**. Synthetic-data performance is not evidence about real students.
