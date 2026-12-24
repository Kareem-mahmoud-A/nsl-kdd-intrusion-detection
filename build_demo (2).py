"""Build the alert-budget page from scores.csv and metrics.json.

    python build_demo.py

Writes index.html with every budget row precomputed, so the page works offline and
on GitHub Pages with no server and no fetch. The threshold rule is the same one
train.py uses: allow the chosen share of normal traffic to raise an alarm, take the
score at that rank, and count everything at or above it.

Every number here is derived from scores.csv; the model-level figures in metrics.json
are reproduced by this script and checked before the page is written.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 0.01
MODELS = [
    ("isolation_forest", "Isolation Forest", "trained on normal traffic only"),
    ("logistic", "Logistic regression", "supervised, 41 features"),
    ("lightgbm", "LightGBM", "supervised, tuned"),
]
FAMILIES = ["DoS", "Probe", "R2L", "U2R"]

frame = pd.read_csv("scores.csv")
metrics = json.loads(Path("metrics.json").read_text())
y = frame["is_attack"].to_numpy()
fam = frame["family"].to_numpy()
normal_mask = y == 0
n_normal = int(normal_mask.sum())
n_attack = int((y == 1).sum())


def roc_pr(scores):
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    fpr = fp / n_normal
    tpr = tp / n_attack
    # collapse tied scores: keep the last index of each distinct score
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    fpr, tpr, tp, fp, s = fpr[last], tpr[last], tp[last], fp[last], s[last]
    fpr0, tpr0 = np.r_[0, fpr], np.r_[0, tpr]
    roc_auc = float(np.sum((fpr0[1:] - fpr0[:-1]) * (tpr0[1:] + tpr0[:-1]) / 2))
    precision = tp / np.maximum(tp + fp, 1)
    recall = tpr
    # average precision over the threshold sweep, recall descending -> ascending
    order2 = np.argsort(recall)
    r_sorted, p_sorted = recall[order2], precision[order2]
    ap = float(np.sum(np.diff(np.r_[0, r_sorted]) * p_sorted))
    return roc_auc, ap, recall, precision, s


def at_budget(scores, target):
    """Allow `target` share of normal traffic through: threshold at that rank."""
    k = max(1, int(np.ceil(target * n_normal)))
    normal_scores = np.sort(scores[normal_mask])[::-1]
    threshold = float(normal_scores[k - 1])
    flagged = scores >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    alerts = tp + fp
    by_family = {f: int((flagged & (fam == f)).sum()) for f in FAMILIES}
    return {
        "thr": round(threshold, 6),
        "alerts": alerts,
        "fp": fp,
        "caught": tp,
        "recall": tp / n_attack,
        "precision": tp / alerts if alerts else 0.0,
        "fam": [by_family[f] for f in FAMILIES],
    }


# budgets from 0.1% to 10% of normal traffic, plus the exact 1% reference
budgets = sorted({round(float(b), 4) for b in np.exp(np.linspace(np.log(0.001), np.log(0.10), 44))} | {TARGET, 0.005, 0.05, 0.10})

models = []
for key, name, note in MODELS:
    scores = frame[key].to_numpy(dtype=float)
    roc_auc, ap, recall, precision, _ = roc_pr(scores)
    idx = np.unique(np.linspace(0, len(recall) - 1, 160).astype(int))
    curve = [[round(float(recall[i]), 4), round(float(precision[i]), 4)] for i in idx]
    rows = [dict(budget=b, **at_budget(scores, b)) for b in budgets]
    # score distribution: 40 bins from the lowest score to 1, counts by class
    low = float(np.floor(scores.min() * 20) / 20)
    hist_n, edges = np.histogram(scores[normal_mask], bins=40, range=(low, 1))
    hist_a, _ = np.histogram(scores[~normal_mask], bins=40, range=(low, 1))
    models.append({
        "key": key, "name": name, "note": note,
        "roc_auc": round(roc_auc, 4), "pr_auc": round(ap, 4),
        "curve": curve, "rows": rows,
        "dist": {"from": round(low, 3), "normal": hist_n.tolist(), "attack": hist_a.tolist()},
    })
    ref = next(r for r in metrics["results"] if r["model"].lower().startswith(name.split()[0].lower()))
    got = next(r for r in rows if abs(r["budget"] - TARGET) < 1e-9)
    print(f"{name:<20} PR-AUC {ap:.3f} (json {ref['pr_auc']:.3f})  ROC-AUC {roc_auc:.3f} (json {ref['roc_auc']:.3f})"
          f"  at 1%: caught {got['caught']} (json {ref['at_1pct_fpr']['caught']})  fp {got['fp']} (json {ref['at_1pct_fpr']['false_alarms']})")
    assert abs(ap - ref["pr_auc"]) < 0.002, "PR-AUC does not reproduce"
    assert got["caught"] == ref["at_1pct_fpr"]["caught"], "caught count does not reproduce"
    assert got["fp"] == ref["at_1pct_fpr"]["false_alarms"], "false alarms do not reproduce"

payload = {
    "budgets": budgets,
    "models": models,
    "facts": {
        "test_rows": int(len(frame)),
        "normal": n_normal,
        "attacks": n_attack,
        "attack_share": n_attack / len(frame),
        "families": {f: int((fam == f).sum()) for f in FAMILIES},
        "train_rows": metrics["train_rows"],
    },
    "meta": {
        "target": TARGET,
        "in_distribution": metrics["in_distribution"],
        "comparison": [
            {
                "model": r["model"],
                "pr_auc": round(r["pr_auc"], 4),
                "roc_auc": round(r["roc_auc"], 4),
                "caught": r["at_1pct_fpr"]["caught"],
                "recall": round(r["at_1pct_fpr"]["recall"], 4),
                "alerts": r["at_1pct_fpr"]["alerts"],
            }
            for r in metrics["results"]
        ],
    },
}

template = Path("demo_template.html").read_text()
html = template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
Path("index.html").write_text(html)
print(f"wrote index.html {len(html):,} bytes, {len(budgets)} budgets, {len(models)} models")
