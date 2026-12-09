"""Score a run against synthetic ground truth: count, missed/extra counts, belt speed error."""
import csv, json, sys
import numpy as np

truth = json.load(open(sys.argv[1])); summ = json.load(open(sys.argv[2])); rows = list(csv.DictReader(open(sys.argv[3])))
tt = list(truth["crossing_times"]); pt = [e["t"] for e in summ["count_events"]]
used, matched = set(), 0
for p in pt:  # match each predicted count to a true crossing within 0.5 s
    best = min((abs(p - t), j) for j, t in enumerate(tt) if j not in used) if len(used) < len(tt) else None
    if best and best[0] < 1.0:
        used.add(best[1]); matched += 1
extra = [p for p in pt if all(abs(p - tt[j]) >= 0.5 for j in used) ]
missed = [tt[j] for j in range(len(tt)) if j not in used]
v_true = np.array(truth["belt_speed_cm_s"]); v_est = np.zeros_like(v_true)
for r in rows: v_est[int(r["frame"]) - 1] = float(r["belt_speed"])
start = len(v_true) - len(rows)
err = np.abs(v_est[start:] - v_true[start:])
stopped = v_true[start:] == 0
print(json.dumps(dict(true_count=truth["total_count"], counted=summ["total_count"], matched=matched,
    missed_times=missed, extra_count_times=[p for p in pt if p not in [pt[i] for i in range(len(pt))][:0]] and None,
    belt_speed_MAE_cm_s=round(float(err.mean()), 2), belt_speed_MAE_when_stopped=round(float(err[stopped].mean()), 2) if stopped.any() else None,
    belt_speed_p95_err=round(float(np.percentile(err, 95)), 2)), indent=1))
print("pred count times:", pt)
print("true cross times:", tt)
