# Model cards: `learner-difficulty` (one per registered version)

Registered model `learner-difficulty` in the MLflow registry on the EC2 server. Machine-readable
cards: `models/track_b/baseline/model_card.json` (v1), `models/track_b/candidate/model_card.json`
(v2), `reports/monitoring/day4_live/challenger_model_card.json` (v3). State on 29 Nov 2026:
`production` → v2; v3 carries `challenger` and `rejected_candidate`.

**Synthetic data:** every version is trained and evaluated on SYNTHETIC learner data only. None is
validated for real students.

**Model identity (Day 1 model gate, Outcome C):** no Phase 1 XGBoost artefact exists
(`docs/monitoring/model_gate_decision.md`). These are the Track B models, and none of them is "the
Phase 1 XGBoost model".

## Common to all versions

| | |
|---|---|
| Purpose | Estimate whether a learner's **next** practice choice will step down in difficulty (`switch_to_lower_difficulty`), so the tutor can show an estimated "may need an easier question" note with a short reason in *My Progress* |
| Intended use | Decision support inside the tutor, shown to the student as an estimate. Monitoring and MLOps demonstration on synthetic traffic. |
| Not for | Grading, ranking or labelling students; any decision about a real student's access, marks or placement; claims about real learning outcomes |
| Features (contract order) | `topic`, `selected_difficulty`, `recent_accuracy`, `mistake_count`, `hint_count`, `response_time_seconds`, `prior_interaction_count`, `previous_difficulty` |
| Target | `switch_to_lower_difficulty` (live label: the learner's next logged interaction is at a lower difficulty) |
| Split | By learner: test learners are never used for training |
| Privacy | Inputs are interaction features only; the live log stores a pseudonymous learner key, never names, emails or answer text (`logging_and_monitoring.md`) |
| Known limitations | Synthetic data; small live volume; topic tags come from a keyword tagger; thresholds were chosen on synthetic data |

## v1: `baseline_logreg_v1`

| | |
|---|---|
| Algorithm | Logistic regression (`C = 1.0`, balanced class weights), decision threshold 0.5 |
| Training data | `data/synthetic/learner_interactions_v1.csv` (sha256 `490506a4…76c3`), 19,341 rows, 560 learners |
| Config | sha256 `76a5a7cd…cad2`; scikit-learn 1.7.2 |
| Metrics | original_test F1 0.5908, ROC-AUC 0.8972; shifted_test F1 0.5427, ROC-AUC 0.8793 |
| Gate | Promotion gate v1 (14 Oct 2026): replaced by v2 (`PROMOTE_CANDIDATE`, `reports/track_b/promotion_decision.json`) |
| Status | Registered as the baseline. Briefly served as `production` during the rollback drill (28 Nov, 19:10–19:16 UTC) and then restored to v2 |

## v2: `candidate_hgb_shifted_v2` (champion)

| | |
|---|---|
| Algorithm | Histogram gradient boosting; decision threshold 0.7 with the difficulty boundary guard |
| Training data | `data/synthetic/learner_interactions_shifted_v1.csv` (sha256 `bae23f2f…dbd9`, LF line endings; the card records the Windows CRLF hash `52876f92…afc0` of the same content), 19,737 rows, 560 learners; seed 20261015 |
| Config | sha256 `9ed91214…444f`; git commit `f3ad06ec`; scikit-learn 1.7.2 |
| Metrics (fixed test sets) | original_test F1 0.7073, ROC-AUC 0.9351, Brier 0.0968; shifted_test F1 0.6828, ROC-AUC 0.9269, Brier 0.1056 |
| Metrics (live, Day 4 window) | F1 0.6649, ROC-AUC 0.9190, Brier 0.1155 on 2,242 labelled simulated rows |
| Operational | p95 latency 3.2 ms; model size 0.29 MB |
| Gate | Promotion gate v1: `PROMOTE_CANDIDATE` over v1 (14 Oct 2026) |
| Status | **`production`.** Served every live and simulated prediction on the server except during the rollback drill |

## v3: retrained challenger (rejected)

| | |
|---|---|
| Origin | Trained automatically by the retraining trigger during the Day 4 experiment (`trig_20261128_184600_8d3892`, 28 Nov 2026 18:51 UTC); nobody trained it by hand |
| Algorithm and training data | Same script, data and seed as v2 (`python_fallback` path of `src.track_b.train_candidate`). Its card repeats v2's `model_id` (`candidate_hgb_shifted_v2`) because the same script produced it; MLflow version 3 is its identity |
| Lineage | MLflow tags `trigger_id`, `snapshot_sha256` `8d1da492…f28a9` (monitoring rows, recorded for lineage, not used for training), `evidence_window_ids`; card: git commit `d57cdab`, config sha256 `f91de6bc…fea2`, dataset sha256 `bae23f2f…dbd9`, seed 20261015 |
| Metrics | Identical to v2 on all three datasets (original_test, shifted_test, live window) |
| Gate | **Promotion gate v2: `REJECT_CHALLENGER_RETAIN_CHAMPION`** (F1 gain 0.0 < 0.01). MLflow run `723513f7…`; `reports/track_b/promotion_decision_v2.json` |
| Status | **Not promoted.** Alias `rejected_candidate`; decision record `decision_record_challenger_v3.md` |
