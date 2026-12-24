"""Build the intrusion-detection platform page from scores.csv, KDDTest+.txt and metrics.json.

    python build_demo.py

Writes index.html with every panel precomputed, so the page works offline and on
GitHub Pages with no server and no fetch. Nothing is invented here: the scores come
from scores.csv, the features from KDDTest+.txt (row i of one is row i of the other,
checked below), and the published figures are read from metrics.json and reproduced
before the page is written.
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
FAMS = ["DoS", "R2L", "Probe", "U2R"]

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

FAMILY_OF = {}
for name in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
             "udpstorm", "processtable", "worm", "mailbomb"]:
    FAMILY_OF[name] = "DoS"
for name in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]:
    FAMILY_OF[name] = "Probe"
for name in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
             "warezclient", "warezmaster", "sendmail", "named", "snmpgetattack",
             "snmpguess", "xlock", "xsnoop", "httptunnel"]:
    FAMILY_OF[name] = "R2L"
for name in ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack", "xterm"]:
    FAMILY_OF[name] = "U2R"

scores = pd.read_csv("scores.csv")
test = pd.read_csv("KDDTest+.txt", names=COLUMNS)
metrics = json.loads(Path("metrics.json").read_text())

test["family"] = test["label"].map(lambda v: "normal" if v == "normal" else FAMILY_OF[v])
assert len(test) == len(scores), "feature file and score file differ in length"
assert (test["family"].values == scores["family"].values).all(), "row alignment broken"

y = scores["is_attack"].to_numpy()
fam = scores["family"].to_numpy()
normal_mask = y == 0
n_normal = int(normal_mask.sum())
n_attack = int((y == 1).sum())


def roc_pr(s):
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    fpr, tpr = fp / n_normal, tp / n_attack
    last = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]
    fpr, tpr, tp, fp = fpr[last], tpr[last], tp[last], fp[last]
    fpr0, tpr0 = np.r_[0, fpr], np.r_[0, tpr]
    roc_auc = float(np.sum((fpr0[1:] - fpr0[:-1]) * (tpr0[1:] + tpr0[:-1]) / 2))
    precision, recall = tp / np.maximum(tp + fp, 1), tpr
    idx = np.argsort(recall)
    ap = float(np.sum(np.diff(np.r_[0, recall[idx]]) * precision[idx]))
    return roc_auc, ap, recall, precision


def at_budget(s, target):
    k = max(1, int(np.ceil(target * n_normal)))
    thr = float(np.sort(s[normal_mask])[::-1][k - 1])
    flagged = s >= thr
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    per_family = {f: int((flagged & (fam == f)).sum()) for f in FAMS}
    return {
        "thr": round(thr, 6), "alerts": tp + fp, "fp": fp, "caught": tp,
        "recall": tp / n_attack, "precision": tp / (tp + fp) if tp + fp else 0.0,
        "fam": [per_family[f] for f in FAMS],
    }


budgets = sorted({round(float(b), 4) for b in np.exp(np.linspace(np.log(0.001), np.log(0.10), 44))}
                 | {TARGET, 0.005, 0.05, 0.10})

models = []
for key, name, note in MODELS:
    s = scores[key].to_numpy(dtype=float)
    roc_auc, ap, recall, precision = roc_pr(s)
    idx = np.unique(np.linspace(0, len(recall) - 1, 160).astype(int))
    hist_n, _ = np.histogram(s[normal_mask], bins=40, range=(0, 1))
    hist_a, _ = np.histogram(s[~normal_mask], bins=40, range=(0, 1))
    models.append({
        "key": key, "name": name, "note": note,
        "roc_auc": round(roc_auc, 4), "pr_auc": round(ap, 4),
        "curve": [[round(float(recall[i]), 4), round(float(precision[i]), 4)] for i in idx],
        "rows": [dict(budget=b, **at_budget(s, b)) for b in budgets],
        "hist": {"normal": hist_n.tolist(), "attack": hist_a.tolist()},
    })
    ref = next(r for r in metrics["results"] if r["model"].lower().startswith(name.split()[0].lower()))
    got = next(r for r in models[-1]["rows"] if abs(r["budget"] - TARGET) < 1e-9)
    assert abs(ap - ref["pr_auc"]) < 0.002, f"PR-AUC drift for {name}"
    assert got["caught"] == ref["at_1pct_fpr"]["caught"], f"caught drift for {name}"
    assert got["fp"] == ref["at_1pct_fpr"]["false_alarms"], f"false alarms drift for {name}"
    print(f"{name:<20} PR-AUC {ap:.3f}  ROC-AUC {roc_auc:.3f}  caught@1% {got['caught']}")

# ---- traffic features -------------------------------------------------------
FEATURES = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
            "serror_rate", "dst_host_srv_count", "same_srv_rate"]
feature_stats, feature_dists = {}, {}
for col in FEATURES:
    values = test[col].to_numpy(dtype=float)
    is_log = col in ("duration", "src_bytes", "dst_bytes", "count", "srv_count", "dst_host_srv_count")
    transformed = np.log10(values + 1) if is_log else values
    lo, hi = float(transformed.min()), float(transformed.max())
    bins = np.linspace(lo, hi, 25)
    hn, _ = np.histogram(transformed[normal_mask], bins=bins)
    ha, _ = np.histogram(transformed[~normal_mask], bins=bins)
    feature_stats[col] = {
        "log": bool(is_log),
        "normal": [round(float(np.median(values[normal_mask])), 3), round(float(np.percentile(values[normal_mask], 95)), 3)],
        "attack": [round(float(np.median(values[~normal_mask])), 3), round(float(np.percentile(values[~normal_mask], 95)), 3)],
        "max": round(float(values.max()), 3),
    }
    feature_dists[col] = {"lo": round(lo, 3), "hi": round(hi, 3), "normal": hn.tolist(), "attack": ha.tolist()}

# scatter: log10 bytes, sampled evenly across classes
rng = np.random.default_rng(7)
pick = np.r_[rng.choice(np.where(normal_mask)[0], 900, replace=False),
             rng.choice(np.where(~normal_mask)[0], 900, replace=False)]
scatter = [[round(float(np.log10(test["src_bytes"].values[i] + 1)), 2),
            round(float(np.log10(test["dst_bytes"].values[i] + 1)), 2),
            int(y[i])] for i in pick]

# connection explorer sample: 420 rows spread over the families
sample_idx = []
for f in ["normal"] + FAMS:
    pool = np.where(fam == f)[0]
    take = min(len(pool), 120 if f == "normal" else 80)
    sample_idx.extend(rng.choice(pool, take, replace=False).tolist())
sample_idx = sorted(int(i) for i in sample_idx)
sample = [{
    "i": i,
    "p": test["protocol_type"].values[i],
    "s": test["service"].values[i],
    "d": float(test["duration"].values[i]),
    "sb": int(test["src_bytes"].values[i]),
    "db": int(test["dst_bytes"].values[i]),
    "c": int(test["count"].values[i]),
    "f": str(fam[i]),
    "sc": [round(float(scores[k].values[i]), 4) for k, _, _ in MODELS],
} for i in sample_idx]

type_counts = test["label"].value_counts()
types = [[str(k), "normal" if k == "normal" else FAMILY_OF[k], int(v)]
         for k, v in type_counts.head(14).items()]

svc = test.groupby("service").agg(n=("label", "size"), attacks=("family", lambda s: int((s != "normal").sum())))
svc = svc.sort_values("n", ascending=False).head(10)
services = [[str(k), int(r.n), round(float(r.attacks / r.n), 3)] for k, r in svc.iterrows()]

proto = test.groupby("protocol_type").agg(n=("label", "size"), attacks=("family", lambda s: int((s != "normal").sum())))
protocols = [[str(k), int(r.n), round(float(r.attacks / r.n), 3)] for k, r in proto.iterrows()]

payload = {
    "budgets": budgets,
    "models": models,
    "facts": {
        "rows": int(len(test)), "normal": n_normal, "attacks": n_attack,
        "attack_share": n_attack / len(test), "train_rows": metrics["train_rows"],
        "families": {f: int((fam == f).sum()) for f in FAMS},
        "types": types, "services": services, "protocols": protocols,
        "feature_stats": feature_stats, "feature_dists": feature_dists,
        "scatter": scatter, "sample": sample,
        "sample_n": len(sample_idx),
    },
    "meta": {
        "target": TARGET,
        "in_distribution": metrics["in_distribution"],
        "comparison": [{"model": r["model"], "pr_auc": round(r["pr_auc"], 4),
                        "roc_auc": round(r["roc_auc"], 4),
                        "caught": r["at_1pct_fpr"]["caught"],
                        "recall": round(r["at_1pct_fpr"]["recall"], 4),
                        "alerts": r["at_1pct_fpr"]["alerts"]} for r in metrics["results"]],
    },
}

template = Path("demo_template.html").read_text()
html = template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
Path("index.html").write_text(html)
print(f"wrote index.html {len(html):,} bytes · {len(budgets)} budgets · sample {len(sample_idx)} connections")
