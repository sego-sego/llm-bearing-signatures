"""Section 2 of the paper (Figure 1, Table 1): IMS Test 1 under a cold-start protocol.

Input: the per-file, per-channel feature table of IMS Test 1 published by Hora and Rezapour
(test1_features.csv, MIT licence, https://github.com/bhavjeetsinghh/ims-bearing-label-free-early-warning,
file data/test1_features.csv), computed by them from the raw NASA files. Per-file health-state
boundaries for bearings 3 and 4 are those distributed with
https://github.com/Miltos-90/Failure_Classification_of_Bearings (see the paper for details).
Everything else (onsets, splits, scores, the figure) is computed here.

usage: python paper/ims_section2.py test1_features.csv out_dir
"""
import sys, json, math, os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

features_csv, out_dir = sys.argv[1:3]
os.makedirs(out_dir, exist_ok=True)
FS = 20480
N_TRAIN_FRAC = 0.30

# ---------------- bearing kinematics (Rexnord ZA-2115) ----------------
n, d, D, alpha = 16, 0.331, 2.815, math.radians(15.17)
fr = 2000 / 60
r = d / D * math.cos(alpha)
FREQ = {"FTF": fr / 2 * (1 - r), "BPFO": n / 2 * fr * (1 - r), "BPFI": n / 2 * fr * (1 + r),
        "BSF": D / (2 * d) * fr * (1 - r * r)}
FREQ["2BSF"] = 2 * FREQ["BSF"]

# ---------------- features ----------------
df = pd.read_csv(features_csv, parse_dates=["timestamp"])
files = df.drop_duplicates("filename").sort_values("timestamp")["filename"].tolist()
idx = {f: i for i, f in enumerate(files)}
df["i"] = df["filename"].map(idx)
NF = len(files)
n_train = round(N_TRAIN_FRAC * NF)
ts = pd.to_datetime(pd.Series(files), format="%Y.%m.%d.%H.%M.%S")
cut_time = ts[n_train - 1]

wide = df.pivot_table(index="i", columns=["bearing", "channel"],
                      values=["rms", "kurtosis_pearson", "skewness", "peak2peak"])

def bearing_feats(b):
    cols = [c for c in wide.columns if c[1] == b]
    X = wide[cols].copy()
    X.columns = [f"{c[0]}_ch{c[2]}" for c in cols]
    return X

# ---------------- labelings ----------------
def ts_index(s):
    return int((ts <= pd.Timestamp(pd.to_datetime(s, format="%Y.%m.%d.%H.%M.%S"))).sum() - 1)

# (A) published per-file state boundaries for Test 1 (as reproduced in
#     github.com/Miltos-90/Failure_Classification_of_Bearings, after Qiu et al. 2006 / later work)
PUB = {
    3: {"suspect": "2003.11.22.09.26.56", "failure": "2003.11.25.10.57.32"},
    4: {"suspect": "2003.11.15.05.18.46", "failure": "2003.11.19.09.06.09"},
}

def onset_pub(b, broad):
    return ts_index(PUB[b]["suspect" if broad else "failure"])

# (B) data-driven: health indicator exceeds baseline mean + k*sd for m consecutive files,
#     baseline estimated only on the training window after run-in
def onset_hi(b, k=3.0, m=5, feat="kurtosis_pearson", runin=150):
    X = bearing_feats(b)
    hi = X[[c for c in X.columns if c.startswith(feat)]].max(axis=1).values
    base = hi[runin:n_train]
    thr = base.mean() + k * base.std()
    above = hi > thr
    run = 0
    for i in range(runin, NF):
        run = run + 1 if above[i] else 0
        if run >= m:
            return i - m + 1, thr
    return None, thr

labelings = {}
for b in (3, 4):
    labelings[f"B{b} published, failure stage only"] = (b, onset_pub(b, False))
    labelings[f"B{b} published, incl. 'suspect'"] = (b, onset_pub(b, True))
    for feat in ("kurtosis_pearson", "rms"):
        o, thr = onset_hi(b, feat=feat)
        labelings[f"B{b} data-driven ({feat.split('_')[0]} > mu+3sd)"] = (b, o)

rows = []
for name, (b, o) in labelings.items():
    rows.append({"labeling": name, "onset_file": o, "onset_time": str(ts[o]) if o is not None else None,
                 "onset_frac": round(o / NF, 3) if o is not None else None,
                 "defect_in_train(first 646)": max(0, n_train - o) if o is not None else 0,
                 "defect_in_test": NF - max(o, n_train) if o is not None else 0})
onsets = pd.DataFrame(rows)

# ---------------- what weighted F1 does a trivial classifier get? ----------------
# Pooled setting as described in the paper: 4 bearings, bearings 1-2 healthy throughout,
# B3 and B4 labelled by a given labeling; train = first 30% in time, test = remaining 70%.
def pooled_labels(o3, o4):
    y = {1: np.zeros(NF, int), 2: np.zeros(NF, int), 3: np.zeros(NF, int), 4: np.zeros(NF, int)}
    y[3][o3:] = 1
    y[4][o4:] = 1
    return y

scen = {
    "published, failure only": (onset_pub(3, False), onset_pub(4, False)),
    "published, incl. suspect": (onset_pub(3, True), onset_pub(4, True)),
    "data-driven kurtosis": (onset_hi(3)[0], onset_hi(4)[0]),
}
trivial = []
for sname, (o3, o4) in scen.items():
    y = pooled_labels(o3, o4)
    yt = np.concatenate([y[b][n_train:] for b in (1, 2, 3, 4)])
    ytr = np.concatenate([y[b][:n_train] for b in (1, 2, 3, 4)])
    pred0 = np.zeros_like(yt)
    trivial.append({"labeling": sname, "pos_train": int(ytr.sum()), "n_train": len(ytr),
                    "pos_test": int(yt.sum()), "n_test": len(yt), "pos_share_test": round(yt.mean(), 3),
                    "F1w_all_healthy": round(f1_score(yt, pred0, average="weighted", zero_division=0), 3),
                    "F1macro_all_healthy": round(f1_score(yt, pred0, average="macro", zero_division=0), 3)})
trivial = pd.DataFrame(trivial)

# ---------------- supervised model trained on first 30% ----------------
def pooled_XY(o3, o4):
    Xs, ys, bs = [], [], []
    y = pooled_labels(o3, o4)
    for b in (1, 2, 3, 4):
        X = bearing_feats(b)
        # channel-agnostic features so one model serves all bearings
        F = pd.DataFrame({f: X[[c for c in X.columns if c.startswith(f)]].mean(axis=1)
                          for f in ("rms", "kurtosis_pearson", "skewness", "peak2peak")})
        Xs.append(F.values); ys.append(y[b]); bs.append(np.full(NF, b))
    return Xs, ys

sup = []
for sname, (o3, o4) in scen.items():
    Xs, ys = pooled_XY(o3, o4)
    Xtr = np.vstack([X[:n_train] for X in Xs]); ytr = np.concatenate([y[:n_train] for y in ys])
    Xte = np.vstack([X[n_train:] for X in Xs]); yte = np.concatenate([y[n_train:] for y in ys])
    if ytr.sum() == 0:
        sup.append({"labeling": sname, "status": "no positive examples in training set: supervised model cannot be trained"})
        continue
    clf = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
    p = clf.predict(Xte)
    sup.append({"labeling": sname, "status": f"trained on {int(ytr.sum())} positives",
                "F1w": round(f1_score(yte, p, average="weighted"), 3),
                "recall_defect": round(recall_score(yte, p), 3)})

# ---------------- rules alone (no ML), thresholds relative to training baseline ----------------
def rule_only(o3, o4, k=3.0, feat="kurtosis_pearson"):
    y = pooled_labels(o3, o4)
    yt, pt = [], []
    for b in (1, 2, 3, 4):
        X = bearing_feats(b)
        hi = X[[c for c in X.columns if c.startswith(feat)]].max(axis=1).values
        base = hi[150:n_train]
        p = (hi > base.mean() + k * base.std()).astype(int)
        yt.append(y[b][n_train:]); pt.append(p[n_train:])
    yt, pt = np.concatenate(yt), np.concatenate(pt)
    return {"F1w": round(f1_score(yt, pt, average="weighted"), 3), "F1macro": round(f1_score(yt, pt, average="macro"), 3),
            "recall_defect": round(recall_score(yt, pt), 3), "precision_defect": round(precision_score(yt, pt, zero_division=0), 3)}

rules = []
for sname, (o3, o4) in scen.items():
    for feat in ("kurtosis_pearson", "rms"):
        rules.append({"labeling": sname, "rule": f"{feat.split('_')[0]} > baseline mu+3sd", **rule_only(o3, o4, feat=feat)})
rules = pd.DataFrame(rules)

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
days = (ts - ts[0]).dt.total_seconds().values / 86400
cut_day = days[n_train - 1]
for bi, b in enumerate((1, 2, 3, 4)):
    X = bearing_feats(b)
    for j, feat in enumerate(("rms", "kurtosis_pearson")):
        ax = axes[bi, j]
        for c in [c for c in X.columns if c.startswith(feat)]:
            ax.plot(days, X[c].values, lw=0.6, label=c.split("_")[-1])
        ax.axvspan(0, cut_day, color="0.85", zorder=0)
        ax.axvline(cut_day, color="k", lw=0.8, ls="--")
        if b in (3, 4):
            ax.axvline(days[onset_pub(b, True)], color="tab:orange", lw=1, label="published: suspect")
            ax.axvline(days[onset_pub(b, False)], color="tab:red", lw=1, label="published: failure")
            o = onset_hi(b, feat=feat)[0]
            if o is not None:
                ax.axvline(days[o], color="tab:purple", lw=1, ls=":", label="data-driven onset")
        if feat == "kurtosis_pearson":
            ax.set_yscale("log")
        ax.set_ylabel(f"B{b} {'RMS, g' if feat == 'rms' else 'kurtosis'}")
        if bi == 0:
            ax.set_title(("RMS" if feat == "rms" else "Kurtosis") + "  (grey = first 30%, training window)")
        if b == 3 and j == 0:
            ax.legend(fontsize=7, loc="upper left", frameon=False)
axes[-1, 0].set_xlabel("days from test start"); axes[-1, 1].set_xlabel("days from test start")
fig.tight_layout(); fig.savefig(os.path.join(out_dir, "ims_timeline.png"), dpi=160)

res = {"n_files": NF, "n_train_files": n_train, "train_ends_at": str(cut_time),
       "defect_frequencies_Hz": {k: round(v, 2) for k, v in FREQ.items()},
       "onsets": onsets.to_dict("records"), "trivial_classifier": trivial.to_dict("records"),
       "supervised_on_first_30pct": sup, "rules_only": rules.to_dict("records")}
json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=1, ensure_ascii=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("train window:", n_train, "files, ends", cut_time, "| defect freqs:", res["defect_frequencies_Hz"])
print(onsets.to_string(index=False)); print(); print(trivial.to_string(index=False)); print()
print(sup); print(); print(rules.to_string(index=False)); print()
