"""Expert-edit experiment: an expert adds ONE statement to existing rule sets, and the edited
rules are recompiled (toolbox arm by default) and evaluated exactly as before.

Question: is the failure of the expert recipe (strategy B) caused by the missing bandwidth
condition? If so, the one-sentence edit should restore it (hand-written reference: ~0.65),
while a neutral edit of similar length (control) should not.

Rules are taken from   runs/<rules model>/<condition>/rep<k>/rules.json   (unchanged on disk);
results go to          runs/<rules model>+<compiler>+tb+edit_<edit>/<condition>/rep<k>/
The edited rules are saved there as rules.json (the original as rules_original.json).
Resume-safe and cached like run_all.py.

usage:
  python src/expert_edit.py config.yaml                       # bandwidth edit, 8 strategy-B rule sets
  python src/expert_edit.py config.yaml --edit neutral        # control edit, same rule sets
  python src/expert_edit.py config.yaml --sets all            # all 20 rule sets
  python src/expert_edit.py config.yaml --sets C1_open:0,1 --no-toolbox
  python src/expert_edit.py config.yaml --summary             # table of what has been run
"""
import argparse, copy, glob, json, os, sys, time
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all
from llm import LLM

# Rule sets of qwen2.5-32b coded as strategy B (resonance band / spectral kurtosis, no width).
B_SETS = {"C1_open": [0, 1, 2, 3], "C2_corrupted": [1, 2, 3, 4]}

EDITS = {
    # the one missing piece of knowledge, stated by an expert
    "bandwidth": {
        "step": ("Constraint on the demodulation band: its width must be at least three times the "
                 "highest envelope frequency that the rules analyse, i.e. at least "
                 "3*(3*max(BPFO, BPFI, 2*BSF) + fr) Hz; never select or use a narrower band, also not "
                 "when it is chosen by spectral kurtosis. The envelope of a band of width W contains "
                 "modulation frequencies up to about W/2 only, so a narrow band removes the fault "
                 "modulation."),
        "purpose": "keep the fault harmonics and sidebands in the demodulated signal",
        "sources": ["expert"],
    },
    # control: an edit of similar length that carries no diagnostic knowledge
    "neutral": {
        "step": ("Documentation requirement: store the sensor mounting position, the sampling "
                 "frequency, the shaft speed and the date of each measurement together with the "
                 "computed scores, so that every result can be traced back to its recording; keep "
                 "the analysis parameters in the same record and do not change them between "
                 "measurements of one machine."),
        "purpose": "traceability of results",
        "sources": ["expert"],
    },
    # second gap (found in Gemma rule sets): absolute thresholds in the conditions, which the
    # compiler implements as hard gates and which make the scores degenerate. Given together
    # with the bandwidth sentence. Note: this concerns the score/decision contract of the
    # harness rather than diagnostic knowledge, and is reported as such.
    "bandwidth_continuous": [
        None,   # placeholder, replaced below by the bandwidth step
        {"step": ("Constraint on the decision conditions: each condition describes evidence, not a "
                  "threshold. Every fault score must increase continuously with the strength of the "
                  "evidence, for example a line-to-background ratio or its logarithm; do not compare "
                  "the evidence with a fixed number, do not set a score to zero below a threshold, and "
                  "do not count how many conditions are met. The decision threshold is applied "
                  "afterwards, by comparison with healthy machines."),
         "purpose": "keep the fault scores continuous so that they can be compared with healthy machines",
         "sources": ["expert"]},
    ],
    # no edit: the unchanged rules recompiled with a new seed (measures compiler variability);
    # seed 0 of "none" is the toolbox arm itself and is read from there, not rerun
    "none": None,
}
EDITS["bandwidth_continuous"][0] = EDITS["bandwidth"]
SEED_STEP = 100   # compile seed j uses seed_base + rep + SEED_STEP * j


def parse_sets(s, cfg):
    if s in (None, "B"):
        return B_SETS
    if s == "all":
        return {c: list(range(cfg["repeats"])) for c in cfg["conditions"]}
    out = {}
    for part in s.split(";"):
        c, reps = part.split(":")
        out[c] = [int(r) for r in reps.split(",")]
    return out


def apply_edit(rules, edit):
    r = copy.deepcopy(rules)
    if EDITS[edit] is None:
        return r
    r.setdefault("preprocessing", [])
    if not isinstance(r["preprocessing"], list):
        r["preprocessing"] = [r["preprocessing"]]
    steps = EDITS[edit] if isinstance(EDITS[edit], list) else [EDITS[edit]]
    r["preprocessing"].extend(copy.deepcopy(steps))
    return r


def edit_run(cfg, rules_model, comp_cfg, comp_llm, cond, rep, edit, toolbox, j=0):
    src = os.path.join(cfg["runs_dir"], rules_model, cond, f"rep{rep}")
    if edit == "none" and j == 0:
        return None   # identical to the toolbox arm
    name = f"{rules_model}+{comp_cfg['name']}" + ("+tb" if toolbox else "") + f"+edit_{edit}"
    out = os.path.join(cfg["runs_dir"], name, cond, f"rep{rep}" + (f"_s{j}" if j else ""))
    if os.path.exists(os.path.join(out, "record.json")):
        rec = json.load(open(os.path.join(out, "record.json")))
        print(f"[{name}/{cond}/rep{rep} s{j}] already done: {rec.get('status')}"
              + (f"  bal_acc={rec['eval']['bal_acc']}" if rec.get("eval") else ""), flush=True)
        return rec
    rules_path = os.path.join(src, "rules.json")
    if not os.path.exists(rules_path):
        print(f"[{name}/{cond}/rep{rep}] no rules at {rules_path} - skipped", flush=True)
        return None
    os.makedirs(out, exist_ok=True)
    rules = json.load(open(rules_path))
    edited = apply_edit(rules, edit)
    json.dump(rules, open(os.path.join(out, "rules_original.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(edited, open(os.path.join(out, "rules.json"), "w"), ensure_ascii=False, indent=1)
    seed = cfg.get("seed_base", 1000) + rep + SEED_STEP * j
    rec = {"model": name, "compile_seed": j, "rules_model": rules_model, "code_model": comp_cfg["name"],
           "arm": ("toolbox_compiler" if toolbox else "fixed_compiler") + "+expert_edit",
           "edit": edit, "condition": cond, "rep": rep, "seed": seed, "status": "started",
           "t_start": time.strftime("%Y-%m-%d %H:%M:%S")}
    return run_all.compile_and_eval(cfg, out, edited, comp_llm, seed, rec, toolbox=toolbox)


def summary(cfg):
    """Per rule set and edit: BA of every compilation (seed j), invalid code counted as 0.25.
    'none' seed 0 is the toolbox arm. Paired sign-flip tests on per-rule-set means."""
    import itertools
    import numpy as np
    recs = {}
    for rp in glob.glob(os.path.join(cfg["runs_dir"], "*+edit_*", "*", "rep*", "record.json")):
        r = json.load(open(rp))
        base = r["model"].split("+edit_")[0]
        recs.setdefault((base, r["edit"], r["condition"], r["rep"]), {})[r.get("compile_seed", 0)] = r
    for (base, e, c, k) in list(recs):
        bp = os.path.join(cfg["runs_dir"], base, c, f"rep{k}", "record.json")
        if os.path.exists(bp):
            recs.setdefault((base, "none", c, k), {})[0] = json.load(open(bp))
    ba = lambda r: (r.get("eval") or {}).get("bal_acc") if r.get("status") == "ok" else 0.25
    edits = [e for e in ("none", "neutral", "bandwidth", "bandwidth_continuous") if any(x[1] == e for x in recs)]
    sets = sorted({(x[0], x[2], x[3]) for x in recs})
    print(f"{'rules':12s} {'condition':14s} rep  " + "  ".join(f"{e:>24s}" for e in edits))
    means = {e: {} for e in edits}
    for (base, c, k) in sets:
        cells = []
        for e in edits:
            d = recs.get((base, e, c, k), {})
            v = [ba(d[j]) for j in sorted(d)]
            if v:
                means[e][(base, c, k)] = float(np.mean(v))
            cells.append(" ".join(f"{x:.2f}" for x in v) + (f" | {np.mean(v):.2f}" if v else ""))
        print(f"{base.split('+')[0]:12s} {c:14s} {k:3d}  " + "  ".join(f"{x:>24s}" for x in cells))
    print("\n(each cell: BA of each compilation | mean; invalid code = 0.25)")
    def signflip(d):
        d = np.asarray(d); obs = d.mean()
        allm = [np.mean(d * np.array(s)) for s in itertools.product([1, -1], repeat=len(d))]
        return obs, float(np.mean([m >= obs - 1e-12 for m in allm]))
    groups = sorted({b.split("+")[0] for b, _, _ in sets})
    for g in groups + (["all"] if len(groups) > 1 else []):
        sel = lambda key: g == "all" or key[0].split("+")[0] == g
        print(f"\n--- rules model: {g}")
        for e in edits:
            v = [m for key, m in means[e].items() if sel(key)]
            rr = [r for (base, ee, c, k), d in recs.items() if ee == e and sel((base,)) for r in d.values()]
            wk = sum(1 for r in rr if (ba(r) or 0) >= 0.55)
            if v:
                print(f"{e:10s}: rule sets {len(v)}, compilations {len(rr)}, mean BA {np.mean(v):.3f}, working {wk}/{len(rr)}")
        for e1, e0 in (("bandwidth", "neutral"), ("bandwidth", "none"), ("neutral", "none"),
                   ("bandwidth_continuous", "bandwidth"), ("bandwidth_continuous", "none")):
            if e1 in means and e0 in means:
                keys = sorted(q for q in set(means[e1]) & set(means[e0]) if sel(q))
                if keys:
                    obs, p = signflip([means[e1][q] - means[e0][q] for q in keys])
                    print(f"{e1} - {e0}: mean paired difference {obs:+.3f} over {len(keys)} rule sets, "
                          f"one-sided sign-flip p = {p:.3f}")
    # compiler variability: SD between compilations of the same rules
    for e in edits:
        sds = [np.std([ba(r) for r in d.values()], ddof=1) for (base, ee, c, k), d in recs.items()
               if ee == e and len(d) > 1]
        if sds:
            print(f"{e:10s}: mean SD between compilations of the same rules {np.mean(sds):.3f}")
    json.dump({e: {f"{b}/{c}/rep{k}": v for (b, c, k), v in m.items()} for e, m in means.items()},
              open(os.path.join(cfg["runs_dir"], "expert_edit_summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--edit", default="bandwidth", choices=sorted(EDITS))
    ap.add_argument("--sets", default="B", help='"B" (default), "all", or "C1_open:0,1;C2_corrupted:2"')
    ap.add_argument("--rules-model", default="qwen2.5-32b")
    ap.add_argument("--no-toolbox", action="store_true", help="compile with the fixed compiler, no toolbox")
    ap.add_argument("--edits", default=None, help='several edits, e.g. "bandwidth,neutral,none"')
    ap.add_argument("--seeds", default="0", help='compile seeds, e.g. "0,1,2" (0 = the first run)')
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    base = os.path.dirname(os.path.abspath(a.config))
    for k in ("runs_dir", "corpus_dir", "data_dir"):
        cfg[k] = cfg[k] if os.path.isabs(cfg[k]) else os.path.join(base, cfg[k])
    if a.summary:
        return summary(cfg)
    toolbox = not a.no_toolbox
    cname = cfg["toolbox_compiler"] if toolbox else cfg["compiler"]
    ccfg = [m for m in cfg["models"] if m["name"] == cname][0]
    comp_llm = LLM(ccfg, os.path.join(cfg["runs_dir"], "_cache", ccfg["name"]))
    sets = parse_sets(a.sets, cfg)
    n = sum(len(v) for v in sets.values())
    edits = a.edits.split(",") if a.edits else [a.edit]
    seeds = [int(j) for j in a.seeds.split(",")]
    print(f"edits={edits}  seeds={seeds}  compiler={cname}  toolbox={toolbox}  rule sets={n}", flush=True)
    jobs = [(j, e, c, k) for j in seeds for e in edits for c, reps in sets.items() for k in reps]
    for j, edit, cond, rep in jobs:   # seed-major order: each pass over the seeds is a complete design
            try:
                edit_run(cfg, a.rules_model, ccfg, comp_llm, cond, rep, edit, toolbox, j)
            except Exception:
                import traceback
                print(f"[{edit}/{cond}/rep{rep}/s{j}] harness error:\n{traceback.format_exc()}", flush=True)
    print("\nDone. Table: python src/expert_edit.py", a.config, "--summary")


if __name__ == "__main__":
    main()
