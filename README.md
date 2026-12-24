# Catching network attacks without drowning the analyst

A SOC analyst cannot chase more than a few thousand alerts. So the real question on a
network intrusion dataset is not "what accuracy can I get" - it is **how many attacks do I
catch if I only allow 1% of normal traffic to raise an alarm?**

![The detection workspace: security overview with the traffic mix, the attack families and detection at the chosen budget.](screenshot.png)

*The alert-budget page, where the false-positive budget is set by hand.*

On the NSL-KDD test set the answer is uncomfortable: the model with the best ranking score
is not the one that catches the most attacks, and none of them catches the rare attacks at all.

**Live demo:** <https://kareem-mahmoud-a.github.io/nsl-kdd-intrusion-detection/>
A six-section workspace over the same 22,544 test connections: security overview, intrusion detection
with the score and the threshold explicit, detector comparison with the precision-recall curves and the
false-positive budget, attack analysis by family, traffic analysis of the 41 connection features, and the
original model evaluation. Every figure is recomputed from `scores.csv` when the page is built, and the
build stops if any published number drifts.

## The data

NSL-KDD, the standard cleaned version of the KDD Cup 99 connection records:

| File | Rows | Share that are attacks |
| --- | --- | --- |
| `KDDTrain+.txt` | 125,973 | 46.5% |
| `KDDTest+.txt` | 22,544 | 56.9% |

41 features per connection (duration, bytes, error rates, service, flag, host statistics),
labelled normal or one of 39 attack types, which group into four families:
**DoS** (7,460 in the test set), **Probe** (2,421), **R2L** (2,885) and **U2R** (67).

Source: <https://github.com/defcom17/NSL_KDD> - both files are in this repo, unmodified.

The test set is the interesting part: it contains attack types that do **not** appear in the
training file. A model that memorises the training attacks looks excellent on a random split
and mediocre here. That is why this dataset is still used, and why the split is not shuffled.

## Results

Test set, 22,544 connections. Everything is measured at a threshold that flags **1% of normal
traffic** (98 false alarms out of 9,711 normal connections).

| Model | PR-AUC | ROC-AUC | Attacks caught | Recall | Alerts |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest, trained on normal traffic only | 0.953 | 0.940 | **6,979** | **54.4%** | 7,077 |
| Logistic regression | 0.865 | 0.791 | 4,813 | 37.5% | 4,911 |
| LightGBM, tuned | **0.968** | **0.964** | 4,932 | 38.4% | 5,030 |

Read that table twice. **LightGBM has the best PR-AUC and ROC-AUC, and it catches 2,047 fewer
attacks than an Isolation Forest that never saw a single labelled attack.** The reason is the
test set: the supervised models learned what the training attacks looked like, and the test
set is full of attacks they have never seen. The unsupervised detector does not need to know
the attack - it only needs the connection to look unlike normal traffic, and that generalises
to new attacks better than a supervised model does at a tight alert budget.

This is the finding of the project, not a bug in it. If you only report PR-AUC you would
deploy the worse system.

### Which families are caught

At the same 1% false-positive rate:

| Family | In the test set | Isolation Forest | LightGBM |
| --- | --- | --- | --- |
| DoS | 7,460 | 5,101 (68.4%) | 4,122 (55.3%) |
| Probe | 2,421 | 1,780 (73.5%) | 810 (33.5%) |
| R2L | 2,885 | 87 (3.0%) | **0** |
| U2R | 67 | 11 (16.4%) | **0** |

R2L (remote-to-local: password guessing, ftp writes) and U2R (user-to-root: buffer overflows,
rootkits) are the attacks that matter most and the ones nobody catches. They are a handful of
connections each in training, they look almost exactly like normal sessions in these 41
features, and the supervised model learned to ignore them. Saying so is more useful than
quoting a 0.97.

### The duplicate problem, in one number

The same LightGBM model, scored on a held-out 15% slice of the **training file**, catches
**100% of attacks** at a 3% false-positive rate. The NSL-KDD training file contains thousands
of near-duplicate connections, so a random holdout is almost the same data as the training
set. Anyone who reports that 100% is measuring duplication, not detection. The honest number
is the 38.4% above, on attack types the model has never seen.

## What this does not do

- **No flow-level or temporal context.** Each connection is scored alone; real intrusions are
  sequences of connections from one host over time, which is where the R2L and U2R detections
  would come from.
- **The data is from 1998-99.** Services, protocols and attack tools have all moved on. This
  is a methodology demonstration, not a deployable IDS.
- **The threshold is fixed at 1% of normal traffic**, which assumes you know the normal base
  rate. In a real network it drifts.
- **The LightGBM scores saturate at 1.0**, so the model is badly calibrated near the top; the
  ranking is fine, the probabilities are not usable as risk estimates.
- **Precision here is flattered by the test set.** 57% of these connections are attacks; a
  real network is under 1%, and precision would collapse. Recall at a fixed false-positive
  rate is the only number that transfers.

## Files

| File | What it is |
| --- | --- |
| `KDDTrain+.txt`, `KDDTest+.txt` | The data, unmodified from the source above |
| `train.py` | Trains the three models, evaluates at the 1% false-positive rate, writes every number here |
| `metrics.json` | All the numbers, including per-family detection rates |
| `scores.csv` | Every test connection with all three models' scores, so you can re-threshold |
| `model.joblib`, `isolation.joblib` | The saved LightGBM and Isolation Forest |
| `index.html` | The demo: threshold slider over the real test scores |
| `pr-curve.png`, `by-family.png`, `alert-budget.png` | The charts |

## Run it

```
pip install -r requirements.txt
python train.py
```

About a minute, most of it the hyperparameter search. Then open `index.html`.

## What the code does, line by line

1. `load()` reads a file, names the 43 columns, and maps the 39 attack types onto the four
   families.
2. `preprocessor()` scales the 38 numeric columns and one-hot encodes protocol, service and flag.
3. `tune_lightgbm()` tries 12 settings on the last 15% of the training file and keeps the best
   PR-AUC. The test file is never used for this.
4. `at_false_positive_rate()` finds the threshold where 1% of normal traffic is flagged, then
   counts what that costs and what it catches.
5. `per_family()` repeats that per attack family - the table above.
6. `summarise()` puts the ranking metrics, the operating point and the family table together
   for one model.
