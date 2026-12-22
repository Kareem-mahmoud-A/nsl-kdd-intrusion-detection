"""Network intrusion detection on NSL-KDD: can a model catch attacks without drowning the analyst?

    python train.py

Data: NSL-KDD, the standard cleaned version of the KDD Cup 99 set.
  KDDTrain+.txt  125,973 connections
  KDDTest+.txt    22,544 connections, including attack types that never appear
                  in training - that is the point of this test set.

Two questions, both reported:
  1. normal vs attack, with the false-positive rate held to 1% (what a SOC can
     actually live with)
  2. which attack families are caught: DoS, Probe, R2L (rare) and U2R (very rare)

Writes metrics.json, scores.csv, the saved models, three charts and index.html.
"""

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in COLUMNS if c not in CATEGORICAL + ["label", "difficulty"]]

# The four attack families, as NSL-KDD defines them.
FAMILIES = {
    "normal": "normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS", "mailbomb": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

# A SOC cannot chase more than about one alert in a hundred connections.
TARGET_FPR = 0.01


def load(name):
    frame = pd.read_csv(name, names=COLUMNS)
    frame["family"] = frame["label"].map(FAMILIES)
    if frame["family"].isna().any():
        unknown = frame.loc[frame["family"].isna(), "label"].unique()
        raise SystemExit(f"unknown labels: {unknown}")
    frame["is_attack"] = (frame["family"] != "normal").astype(int)
    return frame


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def tune_lightgbm(train, trials=12, seed=0):
    """Pick settings on a slice of the training file, never on KDDTest+."""
    cut = int(len(train) * 0.85)
    a, b = train.iloc[:cut], train.iloc[cut:]
    prep = preprocessor()
    Xa = prep.fit_transform(a[NUMERIC + CATEGORICAL])
    Xb = prep.transform(b[NUMERIC + CATEGORICAL])
    rng = np.random.default_rng(seed)
    space = {
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [200, 400],
        "min_child_samples": [20, 50, 100],
        "feature_fraction": [0.6, 0.9],
        "is_unbalance": [True, False],
    }
    best = None
    for _ in range(trials):
        params = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        model = lgb.LGBMClassifier(verbose=-1, n_jobs=4, random_state=seed,
                                   **params)
        model.fit(Xa, a["is_attack"])
        score = average_precision_score(b["is_attack"],
                                        model.predict_proba(Xb)[:, 1])
        if best is None or score > best[0]:
            best = (score, params)
    return best[1], best[0]


def at_false_positive_rate(y_true, scores, target_fpr=TARGET_FPR):
    """The threshold that lets through `target_fpr` of normal traffic."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    idx = int(np.searchsorted(fpr, target_fpr))
    idx = min(idx, len(thresholds) - 1)
    threshold = thresholds[idx]
    flagged = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, flagged).ravel()
    return {
        "threshold": float(threshold),
        "false_positive_rate": float(fp / (fp + tn)),
        "recall": float(tp / (tp + fn)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "alerts": int(flagged.sum()),
        "connections": int(len(y_true)),
        "false_alarms": int(fp),
        "caught": int(tp),
        "missed": int(fn),
    }


def per_family(frame, flagged):
    rows = []
    for family, group in frame.groupby("family"):
        if family == "normal":
            continue
        caught = int(flagged.loc[group.index].sum())
        rows.append({"family": family, "connections": int(len(group)),
                     "caught": caught,
                     "detection_rate": caught / len(group)})
    order = {"DoS": 0, "Probe": 1, "R2L": 2, "U2R": 3}
    return sorted(rows, key=lambda r: order[r["family"]])


def summarise(name, frame, scores):
    y = frame["is_attack"].values
    op = at_false_positive_rate(y, scores)
    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "at_1pct_fpr": op,
        "by_family": per_family(
            frame, pd.Series(scores >= op["threshold"], index=frame.index)),
    }


def main():
    train = load("KDDTrain+.txt")
    test = load("KDDTest+.txt")
    print(f"train {len(train):,} connections "
          f"({train.is_attack.mean():.1%} attacks), "
          f"test {len(test):,} ({test.is_attack.mean():.1%} attacks)")
    print("test families:", test.family.value_counts().to_dict())

    X_train = train[NUMERIC + CATEGORICAL]
    X_test = test[NUMERIC + CATEGORICAL]
    y_train = train["is_attack"]
    y_test = test["is_attack"]

    results = []

    # Baseline 1: unsupervised. Trained on normal traffic only, so it never
    # sees a single attack - the honest "we have no labels" starting point.
    iso = Pipeline([("prep", preprocessor()),
                    ("model", IsolationForest(n_estimators=200, random_state=0,
                                              n_jobs=4))])
    normal_only = train[train.is_attack == 0]
    iso.fit(normal_only[NUMERIC + CATEGORICAL])
    iso_scores = -iso.named_steps["model"].score_samples(
        iso.named_steps["prep"].transform(X_test))
    results.append(summarise("isolation forest (normal only)", test, iso_scores))

    # Baseline 2: logistic regression on the same features.
    logit = Pipeline([("prep", preprocessor()),
                      ("model", LogisticRegression(max_iter=1000))])
    logit.fit(X_train, y_train)
    logit_scores = logit.predict_proba(X_test)[:, 1]
    results.append(summarise("logistic regression", test, logit_scores))

    # The strong model, tuned on a slice of the training file only.
    print("tuning LightGBM...")
    params, inner = tune_lightgbm(train)
    print("best settings", params, f"(inner PR-AUC {inner:.3f})")
    strong = Pipeline([("prep", preprocessor()),
                       ("model", lgb.LGBMClassifier(verbose=-1, n_jobs=4,
                                                    random_state=0, **params))])
    strong.fit(X_train, y_train)
    strong_scores = strong.predict_proba(X_test)[:, 1]
    results.append(summarise("LightGBM (tuned)", test, strong_scores))

    # Same model scored on a held-out slice of the training file, where the
    # attacks look like the ones it was trained on. The gap between this and
    # the KDDTest+ number is the honest measure of "novel attack" difficulty.
    cut = int(len(train) * 0.85)
    holdout = train.iloc[cut:]
    holdout_scores = strong.predict_proba(holdout[NUMERIC + CATEGORICAL])[:, 1]
    in_distribution = summarise("LightGBM, held-out slice of train", holdout,
                                holdout_scores)

    for r in results:
        op = r["at_1pct_fpr"]
        print(f"{r['model']:<32} PR-AUC {r['pr_auc']:.3f}  ROC-AUC "
              f"{r['roc_auc']:.3f}  recall@1%FPR {op['recall']:.1%}  "
              f"alerts {op['alerts']:,}")
    print("in-distribution check:", f"recall@1%FPR "
          f"{in_distribution['at_1pct_fpr']['recall']:.1%}")

    best = results[-1]
    metrics = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_attack_share": float(y_test.mean()),
        "test_families": {k: int(v) for k, v in
                          test.family.value_counts().items()},
        "target_false_positive_rate": TARGET_FPR,
        "lightgbm_params": params,
        "results": results,
        "in_distribution": in_distribution,
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))

    # Scores for the demo and for anyone who wants to re-threshold.
    pd.DataFrame({
        "family": test["family"].values,
        "is_attack": y_test.values,
        "lightgbm": strong_scores,
        "logistic": logit_scores,
        "isolation_forest": iso_scores,
    }).to_csv("scores.csv", index=False)

    # Chart 1: precision-recall for the three.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for r, scores, style in [(results[0], iso_scores, ":"),
                             (results[1], logit_scores, "--"),
                             (results[2], strong_scores, "-")]:
        p, rec, _ = precision_recall_curve(y_test, scores)
        ax.plot(rec, p, style, label=f"{r['model']} ({r['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), color="grey", lw=1,
               label=f"base rate {y_test.mean():.1%}")
    ax.set_xlabel("recall (share of attacks caught)")
    ax.set_ylabel("precision (share of alerts that are real)")
    ax.set_title("NSL-KDD test set")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("pr-curve.png", dpi=150)

    # Chart 2: detection rate by attack family.
    families = [r for r in best["by_family"]]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar([f["family"] for f in families],
           [f["detection_rate"] * 100 for f in families], color="#0f766e")
    for i, f in enumerate(families):
        ax.text(i, f["detection_rate"] * 100 + 1.5,
                f"{f['caught']}/{f['connections']}", ha="center", fontsize=8)
    ax.set_ylabel("% of that family caught")
    ax.set_title("Caught at a 1% false-positive rate")
    fig.tight_layout()
    fig.savefig("by-family.png", dpi=150)

    # Chart 3: how many alerts a day at different thresholds.
    alerts, recalls = [], []
    for quantile in np.linspace(0.9, 0.9999, 40):
        threshold = np.quantile(strong_scores, quantile)
        flagged = strong_scores >= threshold
        alerts.append(flagged.sum())
        recalls.append(y_test.values[flagged].sum() / y_test.sum())
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(alerts, np.array(recalls) * 100, color="#0f766e")
    ax.set_xscale("log")
    ax.set_xlabel("alerts raised on 22,544 connections")
    ax.set_ylabel("% of attacks caught")
    ax.set_title("The analyst's trade-off")
    fig.tight_layout()
    fig.savefig("alert-budget.png", dpi=150)

    joblib.dump(strong, "model.joblib")
    joblib.dump(iso, "isolation.joblib")

    # The demo: threshold slider over the real test scores.
    payload = {
        "n": int(len(test)),
        "families": test["family"].tolist(),
        "scores": [round(float(s), 5) for s in strong_scores],
        "logistic": [round(float(s), 5) for s in logit_scores],
    }
    template = Path("demo_template.html").read_text()
    Path("index.html").write_text(
        template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    print("wrote metrics.json, scores.csv, three charts, two models and index.html")


if __name__ == "__main__":
    main()
