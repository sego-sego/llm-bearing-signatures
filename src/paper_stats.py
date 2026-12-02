"""Recompute every statistic of the paper from the run records (no LLM, no sandbox except the
bandwidth probe). Answers the reviewer points on statistics, thresholds, per-class results,
citations, compiler dominance and the effective demodulation band.

usage:  python src/paper_stats.py config.yaml            -> runs/_stats/  (CSV files + report.md)
        python src/paper_stats.py config.yaml --no-band   (skip the bandwidth probe, ~2 min)

Unit of analysis is the rule set (one Stage-A generation). All intervals are 95 % cluster
bootstrap intervals over rule sets (2000 resamples). Primary hypotheses (Holm-corrected):
  H1  programs that demodulate a band >= 1500 Hz score higher than programs with < 300 Hz
  H2  rule sets coded D (whole-signal envelope) score higher than rule sets coded A or B
  H3  the bandwidth edit raises BA over the unchanged rules (paired, per rule set)
Everything else is reported as exploratory.
"""
import argparse, glob, importlib.util, itertools, json, os, re, sys, types, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics, strategy_code

RNG = np.random.default_rng(20261202)
ARM_OF = lambda a: ("e2e" if "+" not in a else "toolbox" if a.endswith("+tb") else
                    "edit_" + a.split("+edit_")[1] if "+edit_" in a else "compiler")
INV_SB = re.compile(r"(around|at)\s*(fr|1x|shaft)[^.]*(bpf|bsf)")
ABS_THR = re.compile(r"\d")
REL = re.compile(r"healthy|reference|\bsd\b|standard dev")


# --------------------------------------------------------------------------- collection
def collect(runs):
    rows = []
    for rp in glob.glob(os.path.join(runs, "*", "*", "rep*", "record.json")):
        d = os.path.dirname(rp)
        arm_dir = os.path.basename(os.path.dirname(os.path.dirname(d)))
        if arm_dir.startswith("_") or arm_dir.startswith("mock"):
            continue
        cond = os.path.basename(os.path.dirname(d)); repd = os.path.basename(d)
        r = json.load(open(rp))
        rules_model = arm_dir.split("+")[0]
        rep = int(repd[3:].split("_")[0]); cseed = int(repd.split("_s")[1]) if "_s" in repd else 0
        rules_p = os.path.join(runs, rules_model, cond, f"rep{rep}", "rules.json")
        strat = strategy_code.code(json.load(open(rules_p))) if os.path.exists(rules_p) else None
        ev = r.get("eval") or {}
        ok = r.get("status") == "ok"
        rows.append(dict(rules_model=rules_model, arm=ARM_OF(arm_dir), arm_dir=arm_dir, cond=cond, rep=rep,
                         cseed=cseed, ruleset=f"{rules_model}/{cond}/{rep}", strategy=strat, status=r.get("status"),
                         ok=ok, ba=ev.get("bal_acc") if ok else 0.25, placebo=ev.get("placebo_bal_acc") if ok else 0.25,
                         fa=ev.get("false_alarm"), det=ev.get("detection"), rIR=ev.get("recall_IR"),
                         rOR=ev.get("recall_OR"), rB=ev.get("recall_B"), syn=r.get("synthetic_pass"), dir=d))
    D = pd.DataFrame(rows)
    D["main"] = D.arm.isin(["e2e", "compiler", "toolbox"])
    return D


def rule_level(runs, D):
    out = []
    for rs in sorted(D.ruleset.unique()):
        m, c, k = rs.split("/")
        d = os.path.join(runs, m, c, f"rep{k}")
        if not os.path.exists(os.path.join(d, "rules.json")):
            continue
        R = json.load(open(os.path.join(d, "rules.json")))
        rec = json.load(open(os.path.join(d, "record.json")))
        rc, kp = rec.get("rules_check") or {}, rec.get("kin_probe") or {}
        rules = R.get("rules") or []
        txt = lambda r, f: str(r.get(f, "")).lower()
        out.append(dict(ruleset=rs, rules_model=m, cond=c, rep=int(k), strategy=strategy_code.code(R), n_rules=len(rules),
                        mapping_correct=rc.get("mapping_correct"), race_swapped=rc.get("race_swapped"),
                        frac_rules_cited=rc.get("frac_rules_cited"), frac_citations_valid=rc.get("frac_citations_valid"),
                        n_passages_cited=len({s for r in rules for s in (r.get("sources") or [])}),
                        inverted_sidebands=sum(bool(INV_SB.search(txt(r, "modulation") + " " + txt(r, "evidence"))) for r in rules),
                        absolute_thresholds=sum(bool(ABS_THR.search(txt(r, "condition")) and not REL.search(txt(r, "condition")))
                                                for r in rules),
                        kin_formulas_correct=kp.get("n_correct")))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- statistics
def cboot(df, value, by=None, n=2000):
    """Mean of per-rule-set means with a cluster-bootstrap CI over rule sets."""
    g = df.groupby("ruleset")[value].mean()
    v = g.values
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    bs = [RNG.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(v)


def cboot_diff(a, b, n=2000):
    a, b = np.asarray(a), np.asarray(b)
    bs = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(n)]
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def perm(a, b, n=20000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean(); z = np.r_[a, b]; c = 0
    for _ in range(n):
        RNG.shuffle(z); c += abs(z[:len(a)].mean() - z[len(a):].mean()) >= abs(obs) - 1e-12
    return obs, (c + 1) / (n + 1)


def signflip(d):
    d = np.asarray(d, float); obs = d.mean()
    if len(d) <= 16:
        allm = [np.mean(d * np.array(s)) for s in itertools.product([1, -1], repeat=len(d))]
    else:
        allm = [np.mean(d * RNG.choice([1, -1], len(d))) for _ in range(20000)]
    return obs, float(np.mean([m >= obs - 1e-12 for m in allm]))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1, run)
    return adj


def icc1(groups):
    """One-way random-effects ICC(1): share of variance between rule sets."""
    groups = [np.asarray(g, float) for g in groups if len(g) > 1]
    if len(groups) < 2:
        return np.nan
    k = np.mean([len(g) for g in groups]); allv = np.concatenate(groups); gm = allv.mean()
    msb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups) / (len(groups) - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(allv) - len(groups))
    return (msb - msw) / (msb + (k - 1) * msw)


# --------------------------------------------------------------------------- score-level analyses
def score_level(D):
    """Threshold sensitivity, per-class AUC and score degeneracy from cwru_scores.json."""
    from sklearn.metrics import roc_auc_score
    out = []
    for _, r in D[D.ok].iterrows():
        p = os.path.join(r.dir, "cwru_scores.json")
        if not os.path.exists(p):
            continue
        X = pd.DataFrame(json.load(open(p))["rows"])
        row = dict(dir=r.dir)
        for z in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
            pr = metrics.predict(X, ["OR", "IR", "B"], z_thr=z)
            row[f"ba_z{z}"] = metrics.summarize(X, pr)["bal_acc"]
        for c in ("OR", "IR", "B"):
            sub = X[X.cls.isin(["N", c])]
            y = (sub.cls == c).astype(int); s = sub[c].replace([np.inf, -np.inf], np.nan).fillna(sub[c].min() if np.isfinite(sub[c].min()) else 0)
            try:
                row[f"auc_{c}"] = roc_auc_score(y, s)
            except ValueError:
                row[f"auc_{c}"] = np.nan
        with np.errstate(all="ignore"):
            row["degeneracy"] = float(np.mean([X[c].round(9).value_counts(normalize=True).iloc[0] for c in ("OR", "IR", "B")]))
        out.append(row)
    return D.merge(pd.DataFrame(out), on="dir", how="left")


def bandwidth_probe(D, fs=12000.0, rpm=1797.0):
    """Effective demodulation bandwidth of every toolbox program: the toolbox is replaced by an
    instrumented copy that records the band of each filtering call on a test signal; the
    narrowest band is the effective one (no filter call: fs/2)."""
    import dsp_toolbox as real
    fr = rpm / 60; q = 0.3126 / 1.537
    ff = {"fr": fr, "FTF": fr / 2 * (1 - q), "BPFO": 4.5 * fr * (1 - q), "BPFI": 4.5 * fr * (1 + q),
          "BSF": 1.537 / (2 * 0.3126) * fr * (1 - q * q)}
    log = []

    def wrap(name):
        f = getattr(real, name)

        def w(*a, **k):
            r = f(*a, **k)
            fsx = a[1] if len(a) > 1 else k.get("fs", fs)
            try:
                if name == "bandpass":
                    lo, hi = real._clip_band(fsx, a[2] if len(a) > 2 else k["lo"], a[3] if len(a) > 3 else k["hi"]); log.append(hi - lo)
                elif name == "highpass":
                    log.append(fsx / 2 - max(a[2] if len(a) > 2 else k["fc"], 1))
                elif name == "lowpass":
                    log.append(min(a[2] if len(a) > 2 else k["fc"], fsx / 2))
                elif name in ("envelope", "envelope_spectrum"):
                    b = a[2] if len(a) > 2 else k.get("band")
                    if b is not None:
                        lo, hi = real._clip_band(fsx, b[0], b[1]); log.append(hi - lo)
                elif name == "kurtogram_band":
                    log.append(r[1] - r[0])
            except Exception:
                pass
            return r
        return w
    inst = types.ModuleType("dsp_toolbox")
    for n in real.__all__:
        setattr(inst, n, wrap(n))
    inst._clip_band = real._clip_band
    saved = sys.modules.get("dsp_toolbox"); sys.modules["dsp_toolbox"] = inst
    x = np.random.default_rng(0).standard_normal(int(fs)) + 0.5 * np.sin(2 * np.pi * fr * np.arange(int(fs)) / fs)
    out = []
    for _, r in D[D.ok & D.arm_dir.str.contains(r"\+tb")].iterrows():
        mp = os.path.join(r.dir, "module.py")
        log.clear()
        try:
            spec = importlib.util.spec_from_file_location("m", mp); m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m); m.score_segment(x.copy(), fs, dict(ff))
        except Exception:
            continue
        out.append(dict(dir=r.dir, eff_band=min(log) if log else fs / 2))
    sys.modules["dsp_toolbox"] = saved
    return D.merge(pd.DataFrame(out), on="dir", how="left") if out else D.assign(eff_band=np.nan)


# --------------------------------------------------------------------------- report
def fmt(m, lo, hi, n=None):
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]" + (f" (n={n})" if n is not None else "")


def main():
    np.seterr(all="ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--no-band", action="store_true")
    ap.add_argument("--exclude", default="llama3.1-8b", help="rule models left out (pilot), comma-separated")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    base = os.path.dirname(os.path.abspath(a.config))
    runs = cfg["runs_dir"] if os.path.isabs(cfg["runs_dir"]) else os.path.join(base, cfg["runs_dir"])
    out = os.path.join(runs, "_stats"); os.makedirs(out, exist_ok=True)
    D = collect(runs)
    D = D[~D.rules_model.isin([m for m in a.exclude.split(",") if m])]
    print(f"{len(D)} programs, {D.ruleset.nunique()} rule sets, rule models {sorted(D.rules_model.unique())}", flush=True)
    print("score-level analyses ...", flush=True)
    D = score_level(D)
    if not a.no_band:
        print("bandwidth probe ...", flush=True)
        D = bandwidth_probe(D)
    R = rule_level(runs, D)
    D.drop(columns=["dir"]).to_csv(os.path.join(out, "programs.csv"), index=False)
    R.to_csv(os.path.join(out, "rulesets.csv"), index=False)
    L = []
    P = lambda *s: L.append(" ".join(str(x) for x in s))
    M = D[D.main]

    P("# Statistics report\n")
    P("Mean of per-rule-set means, 95 % cluster-bootstrap CI over rule sets. Invalid code = 0.25.\n")
    # ---- 1. conditions x arms
    P("## 1. Balanced accuracy by rule model, condition and arm\n")
    P("| rules | condition | e2e | compiler | toolbox | all arms | placebo (all) | false alarm (toolbox) |")
    P("|---|---|---|---|---|---|---|---|")
    for (m, c), g in M.groupby(["rules_model", "cond"]):
        cells = [fmt(*cboot(g[g.arm == arm], "ba")[:3]) if (g.arm == arm).any() else "-" for arm in ("e2e", "compiler", "toolbox")]
        tb = g[g.arm == "toolbox"]
        P(f"| {m} | {c} | " + " | ".join(cells) + f" | {fmt(*cboot(g, 'ba'))} | {cboot(g, 'placebo')[0]:.2f} | "
          f"{tb.fa.mean():.3f} |" if len(tb) else "-")
    # condition contrasts (exploratory)
    P("\n### Condition contrasts (exploratory; permutation test on per-rule-set means over the three arms)\n")
    for m, g in M.groupby("rules_model"):
        per = g.groupby(["cond", "ruleset"]).ba.mean()
        conds = sorted(per.index.get_level_values(0).unique())
        for x, y in itertools.combinations(conds, 2):
            d, lo, hi = cboot_diff(per[x].values, per[y].values); _, p = perm(per[x].values, per[y].values)
            P(f"- {m}: {x} - {y}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.3f}")

    # ---- 2. primary hypotheses
    P("\n## 2. Primary hypotheses (Holm-corrected)\n")
    prim = []
    if "eff_band" in D and D.eff_band.notna().any():
        B = D[D.eff_band.notna() & D.arm_dir.str.contains(r"\+tb")]
        wide, narrow = B[B.eff_band >= 1500], B[B.eff_band < 300]
        # one value per rule set and band class to respect clustering
        wv = wide.groupby("ruleset").ba.mean().values; nv = narrow.groupby("ruleset").ba.mean().values
        d, lo, hi = cboot_diff(wv, nv); _, p = perm(wv, nv)
        prim.append(("H1 band >= 1500 Hz vs < 300 Hz (toolbox programs)", d, lo, hi, p,
                     f"wide {wide.ba.mean():.2f} ({len(wide)} programs, {(wide.ba >= 0.55).sum()} working), "
                     f"narrow {narrow.ba.mean():.2f} ({len(narrow)}, {(narrow.ba >= 0.55).sum()} working)"))
    rs = M.groupby(["ruleset", "strategy"]).ba.mean().reset_index()
    dv = rs[rs.strategy == "D"].ba.values; abv = rs[rs.strategy.isin(["A", "B"])].ba.values
    if len(dv) and len(abv):
        d, lo, hi = cboot_diff(dv, abv); _, p = perm(dv, abv)
        prim.append(("H2 strategy D vs A or B (rule sets, all rule models, three arms)", d, lo, hi, p,
                     f"D {dv.mean():.2f} (n={len(dv)}), A/B {abv.mean():.2f} (n={len(abv)})"))
    E = D[D.arm.str.startswith("edit_")]
    if len(E):
        T = D[D.arm == "toolbox"].set_index("ruleset").ba
        cell = lambda e: E[E.arm == f"edit_{e}"].groupby("ruleset").ba.apply(list)
        none, bw = cell("none"), cell("bandwidth")
        sets = sorted(set(bw.index) & (set(none.index) | set(T.index)))
        diffs = [np.mean(bw[s]) - np.mean(([T[s]] if s in T.index else []) + (none[s] if s in none.index else [])) for s in sets]
        if diffs:
            obs, p = signflip(diffs)
            bs = [RNG.choice(diffs, len(diffs)).mean() for _ in range(2000)]
            prim.append(("H3 bandwidth edit vs unchanged rules (paired, rule sets)", obs, np.percentile(bs, 2.5),
                         np.percentile(bs, 97.5), p, f"{len(sets)} rule sets: " + ", ".join(sets)))
    if prim:
        adj = holm([x[4] for x in prim])
        P("| hypothesis | difference [95 % CI] | p | p (Holm) | detail |")
        P("|---|---|---|---|---|")
        for (h, d, lo, hi, p, det), pa in zip(prim, adj):
            P(f"| {h} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {pa:.4f} | {det} |")

    # ---- 3. strategy and band tables
    P("\n## 3. Strategy and effective band\n")
    P("| rules | strategy | rule sets | BA all arms | toolbox BA | working (toolbox) |")
    P("|---|---|---|---|---|---|")
    for (m, s), g in M.groupby(["rules_model", "strategy"]):
        tb = g[g.arm == "toolbox"]
        P(f"| {m} | {s} | {g.ruleset.nunique()} | {fmt(*cboot(g, 'ba')[:3])} | {tb.ba.mean():.2f} | {(tb.ba >= 0.55).sum()}/{len(tb)} |")
    if "eff_band" in D and D.eff_band.notna().any():
        B = D[D.eff_band.notna()].copy()
        B["band"] = pd.cut(B.eff_band, [0, 300, 1500, 4000, 1e9], labels=["<300", "300-1500", "1500-4000", ">4000"])
        P("\n| rules | effective band (Hz) | programs | BA | working |")
        P("|---|---|---|---|---|")
        for (m, b), g in B.groupby(["rules_model", "band"], observed=True):
            P(f"| {m} | {b} | {len(g)} | {g.ba.mean():.2f} | {(g.ba >= 0.55).sum()}/{len(g)} |")
        for (b), g in B.groupby("band", observed=True):
            P(f"| all | {b} | {len(g)} | {g.ba.mean():.2f} | {(g.ba >= 0.55).sum()}/{len(g)} |")

    # ---- 4. threshold, per class, degeneracy
    P("\n## 4. Decision threshold, per-class AUC, degenerate scores (main arms)\n")
    zc = [c for c in M.columns if c.startswith("ba_z")]
    P("| rules | arm | " + " | ".join(c.replace("ba_z", "z*=") for c in zc) + " | AUC OR | AUC IR | AUC B | degenerate (>50 % identical) |")
    P("|---|---|" + "---|" * len(zc) + "---|---|---|---|")
    for (m, arm), g in M.groupby(["rules_model", "arm"]):
        P(f"| {m} | {arm} | " + " | ".join(f"{g[c].mean():.2f}" for c in zc) +
          f" | {g.auc_OR.mean():.2f} | {g.auc_IR.mean():.2f} | {g.auc_B.mean():.2f} | {(g.degeneracy > 0.5).mean():.2f} |")
    if len(M):
        rho = spearmanr(M["ba_z3.0"].fillna(0.25), M[["auc_OR", "auc_IR", "auc_B"]].mean(axis=1).fillna(0.5))
        P(f"\nSpearman BA(z*=3) vs mean AUC over programs: rho = {rho.statistic:.2f}, p = {rho.pvalue:.2g}")
        P("Per-class recall at z*=3 (mean): " + ", ".join(f"{c} {M[c].mean():.2f}" for c in ("rIR", "rOR", "rB")) +
          f"; false alarm {M.fa.mean():.3f}")

    # ---- 5. rules vs implementation
    P("\n## 5. Rules versus implementation\n")
    for m, g in M.groupby("rules_model"):
        pv = g.pivot_table(index="ruleset", columns="arm", values="ba")
        for x, y in itertools.combinations([c for c in ("e2e", "compiler", "toolbox") if c in pv], 2):
            s = pv[[x, y]].dropna()
            if len(s) > 3:
                rr = spearmanr(s[x], s[y]); P(f"- {m}: Spearman {x} vs {y} over {len(s)} rule sets: rho = {rr.statistic:.2f}, p = {rr.pvalue:.3f}")
        groups = [gg.ba.values for _, gg in g.groupby("ruleset")]
        P(f"- {m}: ICC(1) across the three arms (share of BA variance due to the rule set): {icc1(groups):.2f}")
    if len(E):
        N = pd.concat([E[E.arm == "edit_none"], D[(D.arm == "toolbox") & D.ruleset.isin(E.ruleset)]])
        groups = [gg.ba.values for _, gg in N.groupby("ruleset")]
        P(f"- repeated compilations of unchanged rules (toolbox, 3 seeds): ICC(1) = {icc1(groups):.2f}, "
          f"mean SD within rule set = {np.mean([np.std(x, ddof=1) for x in groups if len(x) > 1]):.3f}")
    syn = M[M.syn.notna()]
    if len(syn) > 5:
        rr = spearmanr(syn.syn, syn.ba); P(f"- synthetic tests passed vs BA over {len(syn)} programs: rho = {rr.statistic:.2f}, p = {rr.pvalue:.2g}")

    # ---- 6. rule level
    P("\n## 6. Rule level: knowledge, citations, misconceptions\n")
    P("| rules | condition | sets | strategies A/B/C/D | mapping correct | swapped | rules cited | citations valid | passages cited (of 12) | inverted sidebands (sets) | absolute thresholds (rules) | kinematics formulas |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (m, c), g in R.groupby(["rules_model", "cond"]):
        P(f"| {m} | {c} | {len(g)} | " + "/".join(str((g.strategy == s).sum()) for s in "ABCD") +
          f" | {int(g.mapping_correct.fillna(False).sum())}/{len(g)} | {int(g.race_swapped.fillna(False).sum())}/{len(g)} | "
          f"{g.frac_rules_cited.mean():.2f} | {g.frac_citations_valid.mean():.2f} | {g.n_passages_cited.mean():.1f} | "
          f"{(g.inverted_sidebands > 0).sum()}/{len(g)} | {g.absolute_thresholds.sum()}/{g.n_rules.sum()} | "
          f"{g.kin_formulas_correct.mean():.1f}/4 |")

    rep = "\n".join(L)
    open(os.path.join(out, "report.md"), "w").write(rep + "\n")
    print(rep)
    print(f"\nwritten: {out}/report.md, programs.csv, rulesets.csv")


if __name__ == "__main__":
    main()
