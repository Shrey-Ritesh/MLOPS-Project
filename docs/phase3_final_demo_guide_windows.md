# Phase 3 final demo: step-by-step guide (Windows)

**Windows version.** The demo, the talking points and every command run **on the server** are identical to the Mac guide. Only the laptop-side steps (sections 0, A and 7) are written for Windows PowerShell. Use **Windows Terminal** (or PowerShell); Windows 10 and 11 include the `ssh` command, so no PuTTY is needed.

JEE Chemistry tutor · learner-progress model · monitoring, feedback and governance.
Every server command below was tested on the live server on 29 Nov 2026. Copy and paste them as they are.

When you paste a multi-line command, Windows Terminal may ask *"You are about to paste multiple lines"*: click **Paste anyway**. The multi-line commands run on the server (Ubuntu), so they work unchanged.

**Order (follows the graded list):**

| # | Topic | Presenter | Time |
|---|---|---|---|
| 1 | Logging | Person 1 | ~3 min |
| 2 | Model monitoring | Person 1 | ~4 min |
| 3 | Performance dashboard | Person 4 | ~4 min |
| 4 | Drift / degradation experiment + retraining trigger | Person 2 | ~5 min |
| 5 | Model comparison | Person 3 | ~4 min |
| 6 | Governance & model card | Person 4 + all | ~3 min |

Say once at the start: *"Everything here uses synthetic learners and simulated traffic. It demonstrates the MLOps system, not claims about real students."*

---

## A. One-time preparation (do this before the demo day)

**A.1 The key file.** Get `jee-tutor-key.pem` from Shrey privately (never in a group chat; it gives full access to the server) and save it to your Desktop. Windows SSH refuses keys that other users can read, so run this once in PowerShell:

```powershell
icacls "$HOME\Desktop\jee-tutor-key.pem" /inheritance:r /grant:r "$($env:USERNAME):R"
```

**A.2 Your IP in the security group.** The server only accepts listed IP addresses. Search "what is my IP" in a browser, send the address to Shrey, and he adds inbound rules for **SSH (22)** and **HTTP (80)** with your IP (`<your-ip>/32`). If you are on a different network on the day (e.g. college Wi-Fi), the address changes and the rule must be updated.

**A.3 Test once** (with the instance running and today's IP):

```powershell
ssh -i "$HOME\Desktop\jee-tutor-key.pem" ubuntu@<IP> "docker ps --format '{{.Names}}'"
```

The first time it asks *"Are you sure you want to continue connecting?"*: type `yes`. It should list 8 containers.

---

## 0. Setup (15 minutes before)

**0.1 AWS console** (whoever has the AWS login, Shrey, does this, from any laptop or phone, and sends the IP):
1. EC2 → `jee-tutor` → **Start instance**. Wait for "Running" and "2/2 checks passed".
2. Copy the new **Public IPv4 address**.
3. Make sure the security group allows **your** IP for SSH (22) and HTTP (80) (step A.2).

**0.2 PowerShell window 1: set the IP once.** Replace the address with today's IP:

```powershell
$IP = "13.210.241.37"
```

**0.3 PowerShell window 2: tunnel for Grafana (3000) and MLflow (5001).** Leave it running (it prints nothing; that is normal):

```powershell
$IP = "13.210.241.37"
ssh -i "$HOME\Desktop\jee-tutor-key.pem" -N -L 3000:localhost:3000 -L 5001:localhost:5001 ubuntu@$IP
```

**0.4 PowerShell window 1: SSH into the server.** All the server commands below run here, in this window:

```powershell
ssh -i "$HOME\Desktop\jee-tutor-key.pem" ubuntu@$IP
```

then, on the server:

```bash
cd ~/MLOPS-Project
```

**0.5 Check everything is healthy:**

```bash
docker compose ps --format "{{.Service}}: {{.Status}}"
```

Expect 8 services, all `(healthy)`: api, app, chroma, dashboard-adapter, grafana, mlflow, monitor, prometheus.

**0.6 Browser tabs to open:**
- App: `http://<IP>` (port 80), signed in with your test account
- Grafana: sign in at `http://localhost:3000` with the Grafana admin login, then open the experiment link from section 3
- MLflow: `http://localhost:5001/#/models/learner-difficulty/versions/3` (challenger v3; or click **Models** → `learner-difficulty` → **Version 3**)

---

## 1. Logging (Person 1, ~3 min)

> *"Every prediction the app makes is written once to a monitoring database: the features the model saw, the model version, the score, the latency and the status. The learner's identity is replaced by a keyed pseudonym, and the true outcome is joined back automatically."*

**1.1 Make a live prediction.** In the app → **Practice Problems** → answer one question → Submit.

**1.2 Show the new row at the top:**

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
print(f"{'occurred_at':26} {'source':9} {'model':20} {'ver':4} {'alias':10} {'status':7} {'fb':3} {'latency_ms':10} {'label':8}")
for r in db.execute("""SELECT occurred_at, source, model_name, model_version, registry_alias, status, fallback,
                       latency_ms, label_status FROM predictions ORDER BY occurred_at DESC LIMIT 5"""):
    print(f"{r[0]:26} {r[1]:9} {r[2]:20} {r[3]:4} {str(r[4]):10} {r[5]:7} {r[6]:<3} {r[7]:<10} {r[8]:8}")
EOF
```

Point out: model `learner-difficulty` **v2** via alias **production**, status `ok`, fallback `0`, latency of a few ms, label `pending`.

**1.3 Show one full record (versioned, privacy-safe):**

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3, json
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
db.row_factory = sqlite3.Row
r = db.execute("SELECT * FROM predictions WHERE source='live' ORDER BY occurred_at DESC LIMIT 1").fetchone()
rec = dict(r); rec["features"] = json.loads(rec["features"])
print(json.dumps(rec, indent=2))
EOF
```

Point out: `schema_version`, `learner_key` (a pseudonym, not the username), all 8 `features` with a `feature_hash`, `model_version`, `registry_alias`, `latency_ms`, and the label fields filled in later.

**1.4 Label joining: was the model right?** In the app, answer one question at **Medium**, then a second one at **Easy**. Wait about 1 minute (the label joiner runs every minute), then run:

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3, json
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
rows = db.execute("""SELECT occurred_at, features, score, label, label_observed, label_status
                     FROM predictions WHERE source='live' ORDER BY occurred_at DESC LIMIT 6""").fetchall()
print(f"{'answered at':20} {'difficulty picked':18} {'model guessed':24} {'what really happened':32} {'status':8}")
for t, f, score, label, obs, st in rows:
    d = json.loads(f)["selected_difficulty"]
    guess = f"{'easier next' if label else 'not easier'} ({score:.2f})"
    truth = "-" if obs is None else ("next WAS easier" if obs else "next was NOT easier")
    if obs is not None:
        truth += "  (correct)" if obs == label else "  (wrong)"
    print(f"{t[:19]:20} {d:18} {guess:24} {truth:32} {st:8}")
EOF
```

What to point out:
- The newest row is `pending`: the model has guessed, but the truth only exists once the student answers again.
- The Medium row is now **`joined`**: the student's next question was Easy, so the system recorded *"next WAS easier"* (`label_observed = 1`) and compares it with the model's guess (**correct** or **wrong**).
- Easy rows always show a score of 0.00: a student can't step below Easy, and the model's boundary guard enforces that.

> *"The ground truth is simply the student's next choice, so labels arrive on their own. Every joined row tells us whether the model was right, and the monitor turns those into live F1 and ROC-AUC per window, with no manual labelling."*

**1.5 Structured app log** (one JSON line per event, no personal data):

```bash
docker compose logs app --since 30m | grep '"event":"prediction"' | tail -1
```

**1.6 Privacy check, live.** Replace `YOUR_USERNAME` with the account you signed in with. It prints **0**:

```bash
docker compose exec -T monitor sh -c 'grep -c -a "YOUR_USERNAME" /app/data/state/monitoring.sqlite3 || true' </dev/null
```

> *"The database survives redeploys on a Docker volume, is backed up nightly with an integrity check (7 copies kept), and raw rows are kept 30 days, deleted only after a successful backup."*

---

## 2. Model monitoring (Person 1, ~4 min)

> *"A separate monitor service evaluates fixed windows (15 minutes normally, 2 minutes in the experiment). It checks health, input validity, prediction distribution, feature drift and live performance against thresholds written down in advance, and records every breach as an alert."*

**2.1 Monitoring status** (heartbeat, backups, predictions by model, window status, latest alerts):

```bash
docker compose exec -T monitor python -m src.monitoring.status </dev/null | head -45
```

Point out: the heartbeat (seconds ago), the last backup, **2,400+ predictions all from v2 with 0 fallbacks**, and window counts by status.

**2.2 The latest window report.** Today's windows have no traffic, so it shows **`insufficient_data`**, never "healthy":

```bash
docker compose exec -T monitor sh -c 'ls -t /app/data/state/monitoring/windows | head -1 | xargs -I{} cat /app/data/state/monitoring/windows/{}/report.json' </dev/null | python3 -m json.tool | head -30
```

> *"A window with fewer than 10 predictions is reported as insufficient data. We never claim 'no drift' without enough evidence."*

**2.3 A full window from the experiment** (health, validity, drift, performance, alerts):

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3, json
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
wid, status, n, nl, rep = db.execute("SELECT window_id, status, n_predictions, n_labelled, report FROM monitoring_windows WHERE window_id='w-20261128T1846Z-2m'").fetchone()
r = json.loads(rep)
print(wid, "|", status, "|", n, "predictions,", nl, "labelled")
print("health:     ", r.get("health"))
print("validity:   ", r.get("validity"))
print("drift (PSI):", {f: v.get("psi") for f, v in (r.get("drift") or {}).items() if isinstance(v, dict)})
print("prediction PSI:", r.get("prediction_psi"))
print("performance:", r.get("performance"))
print("alerts:", len(r.get("alerts", [])))
EOF
```

Point out: p95 latency ~7 ms, 0 errors and fallbacks, 0 schema failures, `hint_count` PSI **8.25** and `response_time_seconds` **1.40** (alert level 0.20), F1 / ROC-AUC / Brier from joined labels.

**2.4 Alerts fired and recorded during the experiment:**

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
total = db.execute("SELECT COUNT(*) FROM alerts WHERE created_at BETWEEN '2026-11-28T18:30' AND '2026-11-28T19:05'").fetchone()[0]
print(total, "alerts recorded during the Day 4 experiment. Alerts on the shifted features after the shift:\n")
for r in db.execute("""SELECT created_at, window_id, severity, metric, ROUND(value, 3), threshold FROM alerts
                       WHERE window_id >= 'w-20261128T1844Z' AND created_at < '2026-11-28T19:05'
                       AND (metric LIKE '%hint_count' OR metric LIKE '%response_time_seconds') ORDER BY created_at"""):
    print(*r, sep="  |  ")
EOF
```

> *"36 alerts were recorded, each with a timestamp, window ID, severity, metric, value and threshold."*

**2.5 The monitor monitors itself:**

```bash
docker compose ps monitor --format "{{.Service}}: {{.Status}}"
```

`(healthy)` comes from a heartbeat written every tick. After downtime it catches up on up to 96 missed windows.

**Hand over:** *"Person 4 shows the same data on the admin dashboard."*

---

## 3. Performance dashboard (Person 4, ~4 min)

Grafana tab (`http://localhost:3000`) → **JEE Tutor - Model Monitoring**.

**Open the dashboard on the experiment's time range** with this link (PowerShell window 2's tunnel must be running). The range is built into the link, so no typing or time-zone settings are needed:

```
http://localhost:3000/d/jee-tutor-monitoring/?orgId=1&from=1795890600000&to=1795892280000
```

The time picker (top right) then shows **2026-11-29 00:00:00 to 2026-11-29 00:28:00** (IST; the experiment ran 18:34–18:57 UTC = 00:04–00:27 IST). Ending at 00:28 keeps every stat panel on the last shifted window.

> *"An admin-only dashboard: Grafana reads from Prometheus, which scrapes an adapter over the monitoring database, the trigger log and MLflow. It is reachable only through an authenticated tunnel, with sign-up and anonymous access disabled."*

Scroll top to bottom. The graphs show the experiment over time, and the shift is injected at **00:14:56 IST**:

| Panel(s) | What you see | Say |
|---|---|---|
| Total Predictions · Latest Monitoring Window Status | ~2,400 · alert | "Every experiment prediction counted, logged through the live path; the monitor raised an alert on the shifted traffic." |
| Unacknowledged Alerts (graph) | climbs from 0 to 32 critical, 4 warning | "Alerts recorded window by window: 36 in total." |
| P95 Inference Latency · Fallback Rate | ~7 ms · 0 | "Milliseconds per prediction, against a 250 ms warning level; the real model served every request." |
| Prediction Score Distribution (graph) · Prediction Drift (PSI) | ~0.02 | "The model's outputs stayed stable…" |
| Feature-level Drift (PSI) (graph) | `hint_count` and `response_time_seconds` near 0, then a **jump at about 00:21 IST** to 8.25 and ~1.4 | "…while its inputs drifted. The jump comes right after the shift: the first window containing shifted traffic, evaluated once its labels arrived." |
| Model Performance (graph) · Performance Evaluation Status | F1 per window between ~0.57 and ~0.80, ROC-AUC ~0.9 | "Live accuracy from joined labels stayed in its normal range: data drift and performance are reported separately." |
| Total Retraining Triggers · Latest Trigger Outcome · Training Status · Training Runner · Training Exit Code | 0 → **1 at about 00:21 IST** · success · completed · python_fallback · 0 | "The trigger fired on its own as soon as the drift was confirmed, and every stage reports its status." |
| Challenger Registration · Gate Evaluation · Production Promotion · Production Alias Changed · MLflow Model Version | succeeded · pending_evaluation · not_promoted · 0 · **3** | "The challenger became MLflow version 3 and was handed to the gate; automation never touches production." |
| Retraining Cooldown Active · Cooldown Remaining · Retraining Runs Today | active for ~5 min after the fire · 1 run | "The cooldown blocked any repeat run." |

"Gate Evaluation: pending_evaluation" is the trigger's hand-off; the gate's decision is shown in section 5.

**Hand over:** *"Person 2 explains the experiment behind that jump."*

---

## 4. Drift experiment and retraining trigger (Person 2, ~5 min)

> *"We ran the experiment on the deployed system on 28 November: held-out test learners answered through the real inference path, 1,500 rows of normal traffic, then at 18:44:56 a documented shift: response times × 0.45 and hint count + 2."*

**4.1 Detection, window by window:**

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3, json
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
print(f"{'window':22} {'phase':8} {'n':>4}  {'PSI hint_count':>14}  {'PSI response_time':>17}  {'F1':>6}")
for wid, n, rep in db.execute("""SELECT window_id, n_predictions, report FROM monitoring_windows
                                WHERE window_start >= '2026-11-28T18:34' AND window_start < '2026-11-28T18:52' ORDER BY window_start"""):
    r = json.loads(rep); d = r.get("drift") or {}; p = r.get("performance") if isinstance(r.get("performance"), dict) else {}
    phase = "control" if wid < "w-20261128T1844Z" else "SHIFT"
    print(f"{wid:22} {phase:8} {n:>4}  {d.get('hint_count', {}).get('psi', '-'):>14}  {d.get('response_time_seconds', {}).get('psi', '-'):>17}  {p.get('f1', '-'):>6}")
EOF
```

> *"In the control phase both features stay far below 0.2. From the shift they jump to 8.25 and about 1.4. That's data drift, clearly detected. F1 stays in its normal range: the model is robust to a pure feature shift, and we report data drift and performance separately."*

**4.2 The trigger fired on its own:**

```bash
docker compose exec -T monitor python - <<'EOF'
import json
for line in open("/app/data/state/retraining/trigger_events.jsonl"):
    e = json.loads(line)
    for k in ("trigger_id", "fired_at", "condition_met", "evidence_window_ids", "data_snapshot_sha256", "training_status",
              "training_runner", "training_exit_code", "registration_status", "mlflow_model_version", "gate_status",
              "promotion_status", "production_alias_changed", "cooldown_until", "status"):
        print(f"{k:26} {e.get(k)}")
print("\nstate:", open("/app/data/state/retraining/trigger_state.json").read())
EOF
```

> *"One event, fired automatically on the first window containing the shift, 6.4 minutes after it. Nobody ran training by hand. Each stage reports its status: snapshot hashed, training completed, the challenger registered as MLflow version 3, the gate pending, production untouched. `total_runs: 1`: zero triggers in the control phase, and the cooldown stopped repeat runs."*

**4.3 The policy was declared in advance:**

```bash
sed -n '/trigger_conditions:/,/guardrails:/p' configs/monitoring/retrain_trigger.yaml
```

**4.4 Lineage on the challenger.** Show it in the MLflow tab first (tunnel must be running):

```
http://localhost:5001/#/models/learner-difficulty/versions/3
```

(Or open `http://localhost:5001` → **Models** in the top bar → `learner-difficulty` → **Version 3**.) Point out the aliases `challenger` and `rejected_candidate`, and the **Tags**: `trigger_id`, `snapshot_sha256`, `evidence_window_ids`, `gate_decision`. The same from the terminal:

```bash
docker compose exec -T monitor python - <<'EOF' 2>/dev/null
import mlflow
c = mlflow.MlflowClient(); name = "learner-difficulty"
print("aliases:", {a: c.get_model_version_by_alias(name, a).version for a in ("production", "challenger", "rejected_candidate")})
for v in sorted(c.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
    print(f"v{v.version}:", {k: v.tags[k] for k in ("role", "trigger_id", "snapshot_sha256", "evidence_window_ids", "status", "gate_decision") if k in v.tags})
EOF
```

Report file: `reports/drift/live_drift_experiment_report.md`.

**Hand over:** *"Person 3 shows what happened to that challenger."*

---

## 5. Model comparison (Person 3, ~4 min)

> *"Promotion Gate v2 was frozen before any Phase 3 challenger existed. It keeps every Phase 2 threshold and adds calibration, latency and size budgets, an identical-rows check, a live-window check and mandatory human approval."*

**5.1 The gate was committed in advance:**

```bash
git log -1 --format="%h  %ci  %s" -- configs/track_b/promotion_gate_v2.yaml
```

Frozen on **26 Nov**; the challenger was trained on **28 Nov**.

**5.2 Champion vs challenger on three datasets, identical rows:**

```bash
python3 - <<'EOF'
import json
c = json.load(open("reports/track_b/model_comparison_v2.json")); d = json.load(open("reports/track_b/promotion_decision_v2.json"))
print(f"{'dataset':15} {'rows':>6}  {'identical':9}  champion v2 F1/AUC/Brier      challenger v3 F1/AUC/Brier")
for ds in ("original_test", "shifted_test", "live_window"):
    x = c["datasets"][ds]; f = lambda m: "{f1:.4f} / {roc_auc:.4f} / {brier:.4f}".format(**x[m]["metrics"])
    print(f"{ds:15} {x['n_rows']:>6}  {str(x['identical_rows']):9}  {f('champion'):28} {f('challenger')}")
print("\nDECISION:", d["decision"], "| MLflow run:", d["mlflow_run_id"])
EOF
```

> *"Both scored on byte-identical rows. The challenger matched the champion exactly, so it offered no improvement over the required 0.01 F1 gain, and the gate kept the proven champion. That's the protection working: a model is promoted only when it is measurably better."*

**5.3 The registry follows the decision, and the rollback drill:**

```bash
python3 - <<'EOF'
import json
for e in json.load(open("reports/track_b/registry_alias_history.json"))["alias_history"]:
    print(e["at"], e["action"], e["alias"], e.get("from_version"), "->", e["to_version"], "|", e.get("reason") or e.get("gate_decision"))
EOF
```

> *"v3 was tagged `rejected_candidate`. Then we rolled production back to v1 and forward to v2: the running app switched models within a minute, with no rebuild or restart."*

**5.4 Proof the live app followed the alias** (predictions by model version):

```bash
docker compose exec -T monitor python - <<'EOF'
import sqlite3
db = sqlite3.connect("file:/app/data/state/monitoring.sqlite3?mode=ro", uri=True)
print(f"{'model':20} {'ver':12} {'alias':10} {'source':9} {'n':>5}  first -> last")
for r in db.execute("""SELECT model_name, model_version, COALESCE(registry_alias,'-'), source, COUNT(*), MIN(occurred_at), MAX(occurred_at)
                       FROM predictions GROUP BY 1, 2, 3, 4 ORDER BY 6"""):
    print(f"{r[0]:20} {r[1]:12} {r[2]:10} {r[3]:9} {r[4]:>5}  {r[5][:19]} -> {r[6][:19]}")
EOF
```

Point out: v1 served 19:12–19:15 and v2 from 19:17. The first `local-joblib` rows are the champion's file from before the registry was seeded.

**Hand over:** *"Person 4 closes with governance."*

---

## 6. Governance & model card (Person 4 + all, ~3 min)

> *"Everything is tied together in a governance pack: model cards for every version, the decision record, an audit trail of which model served which prediction, retention and privacy rules, roles and the rollback procedure."*

**6.1 The pack:**

```bash
ls docs/governance/
sed -n '1,25p' docs/governance/README.md
```

**6.2 Model cards (v1, v2, v3):**

```bash
grep -n "^## " docs/governance/model_cards.md
```

**6.3 The audit trail:** re-run **5.4**. Every prediction records the model version and alias that served it.

**6.4 Honest model identity (Day 1 model gate, Outcome C):**

```bash
sed -n '1,4p' docs/monitoring/model_gate_decision.md
```

> *"No Phase 1 XGBoost artefact exists; the champion is the Track B model, labelled synthetic everywhere it appears."*

**Close:** *"The result is a monitored, governed release candidate with an automated drift-to-retraining loop, demonstrated on synthetic traffic."*

---

## 7. After the demo

1. Close the tunnel in PowerShell window 2 (`Ctrl+C`).
2. Leave the SSH session in window 1 (`exit`).
3. AWS console → `jee-tutor` → **Stop instance** (never Terminate).

## If something goes wrong

| Problem | Fix |
|---|---|
| SSH or the app times out | Your IP isn't allowed: security group → add or update the SSH (22) and HTTP (80) rules with your current IP (step A.2) |
| `UNPROTECTED PRIVATE KEY FILE` or `bad permissions` | Run the `icacls` command from step A.1 again |
| `ssh` is not recognized | Settings → Apps → Optional features → add **OpenSSH Client**, then reopen PowerShell |
| Pasting a multi-line command asks for confirmation | Click **Paste anyway**; the command runs on the server |
| A service isn't `(healthy)` | `docker compose ps`, wait 1–2 minutes after start; then `docker compose logs --tail 30 <service>` |
| Label still `pending` in 1.4 | The joiner runs every minute; wait another minute and re-run 1.2 |
| Grafana panels empty | Open the experiment link from section 3 again (it sets the exact range), then refresh (↻ next to the time picker) |
| `localhost:3000` or `localhost:5001` doesn't load | PowerShell window 2's tunnel isn't running; start it again (step 0.3) |
| Command shows `jee-tutor:local` or pull errors | Only for `docker compose up/run`, which the demo doesn't use. If needed, first run `export APP_IMAGE=$(docker inspect -f '{{.Config.Image}}' $(docker compose ps -q app))` |
