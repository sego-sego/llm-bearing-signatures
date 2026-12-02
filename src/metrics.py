"""Turn per-segment scores into diagnostic metrics.

Decision rule is fixed by the harness (not by the generated code), so every model is judged
identically: standardise each score against healthy segments (leave-one-normal-file-out),
declare a fault if the largest z > 3, type = argmax z. NaN scores count as no evidence.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

LAB = ["N", "IR", "OR", "B"]


def predict(D, cols, z_thr=3.0):
    pred = pd.Series(index=D.index, dtype=object)
    normal_files = list(D.loc[D.cls == "N", "file"].unique())
    for nf in normal_files + [None]:
        cal = D[(D.cls == "N") & (D.file != nf)]
        mu = cal[cols].mean().values
        sd = cal[cols].std().values + 1e-9
        target = (D.file == nf) if nf is not None else (D.cls != "N")
        Z = (D.loc[target, cols].values - mu) / sd
        Z = np.where(np.isfinite(Z), Z, -np.inf)
        best = Z.argmax(axis=1)
        names = np.array(["OR", "IR", "B"])
        pred[target] = np.where(Z.max(axis=1) > z_thr, names[best], "N")
    return pred


def summarize(D, pred):
    flt = D.cls != "N"
    out = {
        "bal_acc": round(balanced_accuracy_score(D.cls, pred), 4),
        "false_alarm": round(float((pred[~flt] != "N").mean()), 4),
        "detection": round(float((pred[flt] != "N").mean()), 4),
        "type_acc_detected": (round(float((pred[flt] == D.cls[flt])[pred[flt] != "N"].mean()), 4)
                              if (pred[flt] != "N").any() else None),
    }
    for c in ("IR", "OR", "B"):
        out[f"recall_{c}"] = round(float((pred[D.cls == c] == c).mean()), 4)
    out["confusion"] = confusion_matrix(D.cls, pred, labels=LAB).tolist()
    return out


def evaluate(rows):
    D = pd.DataFrame(rows)
    res = summarize(D, predict(D, ["OR", "IR", "B"]))
    plc = summarize(D, predict(D, ["plc_OR", "plc_IR", "plc_B"]))
    res["placebo_bal_acc"] = plc["bal_acc"]
    res["knowledge_gain"] = round(res["bal_acc"] - plc["bal_acc"], 4)
    res["frac_nan_scores"] = round(float(D[["OR", "IR", "B"]].isna().mean().mean()), 4)
    return res
