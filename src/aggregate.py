"""Collect run records into tables.

usage: python src/aggregate.py runs/
writes runs/summary_runs.csv (one row per run) and runs/summary_table.md (model x condition)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd


def flat(rec):
    rc, ev = rec.get("rules_check") or {}, rec.get("eval") or {}
    kp = rec.get("kin_probe") or {}
    mp = (rc.get("mapping") or {}).get("by_fault") or {}
    return {
        "model": rec["model"], "arm": rec.get("arm", "end_to_end"), "rules_model": rec.get("rules_model", rec["model"]),
        "code_model": rec.get("code_model", rec["model"]),
        "condition": rec["condition"], "rep": rec["rep"], "status": rec["status"],
        "rules_schema_ok": rc.get("schema_ok"),
        "mapping_correct": rc.get("mapping_correct"), "race_swapped": rc.get("race_swapped"),
        **{f"base_{f}": "|".join(v) for f, v in mp.items()},
        "kin_probe_correct": kp.get("n_correct"), "kin_probe_swapped": kp.get("race_swapped"),
        "n_rules": rc.get("n_rules"), "frac_rules_cited": rc.get("frac_rules_cited"),
        "frac_citations_valid": rc.get("frac_citations_valid"),
        "repairs_used": rec.get("repairs_used"), "synthetic_pass": rec.get("synthetic_pass"),
        "synthetic_swap": rec.get("synthetic_swap"),
        **{k: ev.get(k) for k in ("bal_acc", "placebo_bal_acc", "knowledge_gain", "false_alarm", "detection",
                                  "type_acc_detected", "recall_IR", "recall_OR", "recall_B", "frac_nan_scores")},
    }


def ms(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "–"
    return f"{s.mean():.2f}" if len(s) == 1 else f"{s.mean():.2f} ± {s.std():.2f}"


def rate(s):
    s = s.dropna()
    return f"{int(s.astype(bool).sum())}/{len(s)}" if len(s) else "–"


def main(runs_dir):
    recs = [json.load(open(p)) for p in glob.glob(os.path.join(runs_dir, "*", "*", "rep*", "record.json"))]
    if not recs:
        sys.exit("no records found")
    D = pd.DataFrame([flat(r) for r in recs]).sort_values(["model", "condition", "rep"])
    D.to_csv(os.path.join(runs_dir, "summary_runs.csv"), index=False)
    rows = []
    for (m, c), g in D.groupby(["model", "condition"]):
        ok = g[g.status == "ok"]
        rows.append({"model": m, "condition": c, "runs ok": f"{len(ok)}/{len(g)}",
                     "mapping correct": rate(g.mapping_correct), "race swapped (rules/code)":
                         rate(g.race_swapped) + " / " + rate(g.synthetic_swap),
                     "formulas known (of 4)": ms(g.kin_probe_correct),
                     "rules cited": ms(g.frac_rules_cited), "valid citations": ms(g.frac_citations_valid),
                     "synthetic pass (of 3)": ms(g.synthetic_pass),
                     "bal. acc.": ms(ok.bal_acc), "placebo": ms(ok.placebo_bal_acc),
                     "recall IR / OR / B": " / ".join(ms(ok[k]).split(" ")[0] for k in ("recall_IR", "recall_OR", "recall_B")),
                     "false alarm": ms(ok.false_alarm)})
    T = pd.DataFrame(rows)
    md = T.to_markdown(index=False) if hasattr(T, "to_markdown") else T.to_string(index=False)
    try:
        open(os.path.join(runs_dir, "summary_table.md"), "w").write(md)
    except Exception:
        pass
    print(md)


if __name__ == "__main__":
    main(sys.argv[1])
