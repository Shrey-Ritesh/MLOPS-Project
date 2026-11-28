## Detection report (shift at 2026-11-28T18:44:56.000Z)

Windows: 10 total, 5 control, 4 shifted (0 / 1 insufficient_data); straddling excluded: w-20261128T1844Z-2m.

### Control phase (before the shift)

Drift/performance false alarms: **5** windows (rate 1.0).

| Category | Windows alerting |
|---|---|
| drift | 5 |
| performance | 3 |

### Detection after the shift

| Metric | Category | First window | Evaluated at | Delay (min) | Shifted windows alerting | Control windows alerting |
|---|---|---|---|---|---|---|
| FEATURE_DRIFT:psi:hint_count | drift | w-20261128T1846Z-2m | 2026-11-28T18:53:20.806Z | 8.4 | 3 (0.75) | 0 |
| FEATURE_DRIFT:psi:response_time_seconds | drift | w-20261128T1846Z-2m | 2026-11-28T18:53:20.806Z | 8.4 | 3 (0.75) | 0 |
| FEATURE_DRIFT:psi:prior_interaction_count | drift | w-20261128T1846Z-2m | 2026-11-28T18:53:20.806Z | 8.4 | 3 (0.75) | 5 |
| CATEGORICAL_DRIFT:psi:topic | drift | w-20261128T1846Z-2m | 2026-11-28T18:53:20.806Z | 8.4 | 2 (0.5) | 5 |
| PERFORMANCE_DEGRADATION:f1_drop | performance | w-20261128T1846Z-2m | 2026-11-28T18:53:20.806Z | 8.4 | 2 (0.5) | 3 |

### Data drift vs performance degradation

- Data drift: first detected by `FEATURE_DRIFT:psi:hint_count` after 8.4 min
- Performance: first detected by `PERFORMANCE_DEGRADATION:f1_drop` after 8.4 min

| | Windows | Mean F1 | Mean ROC-AUC | Mean Brier |
|---|---|---|---|---|
| Before shift | 5 | 0.6625 | 0.9207 | 0.1086 |
| After shift | 3 | 0.6163 | 0.8998 | 0.1261 |

