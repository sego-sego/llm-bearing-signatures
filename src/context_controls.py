"""Context controls: why did IRRELEVANT documents (C3) give the best rules?

Two explanations are separated by two new conditions, run exactly like the main ones
(same model, prompts, seeds, repeats and the same three arms: end-to-end, fixed compiler,
toolbox compiler):

  C0p_policy_only   the C1-C3 instruction ("base the rules on the document excerpts below,
                    cite chunk_ids ...") but NO excerpts. If C0p ~ C3, the effect of C3 comes
                    from the instruction (nothing usable -> the model writes a short generic
                    recipe), not from the pump documents.
  C3s_scrambled     the same 12 C3 passages with the words of each passage shuffled (fixed
                    random seed): same vocabulary and length, no meaning. If C3s ~ C3, any
                    text of that length is enough; if C3s ~ C0p, it is the instruction.
  C3n_offdomain     lexical-priming control: 12 passages of the same length (380 words) of
                    non-technical English (kantlipsum pseudo-philosophy,
                    corpus/controls/offdomain_kant.json), words shuffled exactly like C3s.
                    C3s and C3n differ only in vocabulary: if C3n ~ C3s, the effect is not
                    lexical priming by technical words; if C3n ~ C0p, it is.
  C3k_offdomain_coherent   (optional) the same off-domain passages, not shuffled.

The C3 passages are taken from the existing C3 runs (context.json) so that they are
identical to the main experiment; if none is found they are retrieved again.

Results go to runs/<model>/<condition>/rep<k>/ and, for the compilers,
runs/<model>+<compiler>[+tb]/<condition>/rep<k>/ - next to the main conditions, so that
src/aggregate.py includes them. Resume-safe and cached like run_all.py.

usage:
  python src/context_controls.py config.yaml                       # both conditions, all arms
  python src/context_controls.py config.yaml --conditions C0p_policy_only
  python src/context_controls.py config.yaml --no-compiler         # skip the fixed-compiler arm
  python src/context_controls.py config.yaml --summary             # table + strategies
"""
import argparse, glob, json, os, random, re, sys, traceback
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all, prompts, retrieve, strategy_code
from llm import LLM

NEW = ("C0p_policy_only", "C3s_scrambled", "C3n_offdomain")
OFFDOMAIN = os.path.join(os.path.dirname(HERE), "corpus", "controls", "offdomain_kant.json")
STOP = set("""a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each few for from
further had has have having he her here hers him his how i if in into is it its itself just me
more most my no nor not now of off on once only or other our ours out over own same she should so
some such than that the their theirs them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your
yours one two three may must might shall upon thus therefore however since whereas""".split())
EMPTY_BLOCK = "Document excerpts:\n(no excerpts)"

_orig_stage_a = prompts.stage_a_messages
_MODE = {"policy_only": False}


TECH = set("""bearing bearings race races raceway ball balls roller rolling element elements cage shaft
rotor rotation rotating speed rpm frequency frequencies hz harmonic harmonics sideband sidebands
vibration vibrations accelerometer sensor signal signals spectrum spectra spectral envelope filter
filtering filtered band bandpass resonance resonant amplitude kurtosis noise impact impacts impulse
impulsive fault faults defect defects damage wear diagnosis diagnostic diagnostics monitoring
condition machine machinery pump pumps impeller motor gear gearbox load lubrication seal seals
cavitation pressure flow fluid temperature misalignment imbalance unbalance coupling housing
measurement sampling""".split())


def lexical_overlap(ctx, ref=None):
    """Share of word tokens that are machinery / signal-processing terms (list TECH)."""
    words = [w for c in ctx for w in re.findall(r"[a-z]+", c["text"].lower())]
    return sum(w in TECH for w in words) / max(len(words), 1)


def _stage_a(chunks):
    """C0p: the with_context instruction with an empty excerpt block; otherwise unchanged."""
    if not _MODE["policy_only"]:
        return _orig_stage_a(chunks)
    s = prompts._sections(os.path.join(prompts.ROOT, "prompts", "stage_a_extract.md"))
    user = s["USER"].replace("{CONTEXT_POLICY}", s["with_context"]).replace("{CONTEXT_BLOCK}", EMPTY_BLOCK)
    return [{"role": "system", "content": s["SYSTEM"]}, {"role": "user", "content": user}]


prompts.stage_a_messages = _stage_a          # run_all.one_run looks it up through the module


def c3_chunks(cfg, model_name):
    for p in sorted(glob.glob(os.path.join(cfg["runs_dir"], model_name, "C3_irrelevant", "rep*", "context.json"))):
        ctx = json.load(open(p))
        if ctx:
            return ctx, p
    chunks = retrieve.load_chunks(os.path.join(cfg["corpus_dir"], run_all.CONDITIONS["C3_irrelevant"]))
    ctx = [{"chunk_id": x["chunk_id"], "doc_id": x["doc_id"], "text": x["text"]}
           for x in retrieve.retrieve(chunks, cfg.get("retriever", "bm25"), cfg.get("k_per_query", 3),
                                      cfg.get("max_chunks", 12))]
    return ctx, "retrieved again"


def scramble(ctx, seed=12345):
    rng = random.Random(seed)
    out = []
    for c in ctx:
        w = c["text"].split()
        rng.shuffle(w)
        out.append(dict(c, text=" ".join(w)))
    return out


def _label(arm, model_name):
    if arm == model_name:
        return "end-to-end"
    return ("toolbox " if arm.endswith("+tb") else "compiler ") + arm[len(model_name) + 1:].replace("+tb", "")


def summary(cfg, model_name):
    import numpy as np
    conds = ["C0_none", "C0p_policy_only", "C1_open", "C2_corrupted", "C3_irrelevant", "C3s_scrambled",
             "C3n_offdomain", "C3k_offdomain_coherent"]
    arms = [model_name] + sorted({os.path.basename(p) for p in glob.glob(os.path.join(cfg["runs_dir"], model_name + "+*"))
                                  if "+edit_" not in p})
    ba = lambda r: (r.get("eval") or {}).get("bal_acc") if r.get("status") == "ok" else 0.25
    print(f"{'condition':17s} {'strategies A/B/C/D':19s} " + "  ".join(f"{_label(a, model_name):>30s}" for a in arms)
          + "   mean")
    per = {}
    for c in conds:
        rdirs = sorted(glob.glob(os.path.join(cfg["runs_dir"], model_name, c, "rep*")))
        if not rdirs:
            continue
        codes = []
        for d in rdirs:
            p = os.path.join(d, "rules.json")
            codes.append(strategy_code.code(json.load(open(p))) if os.path.exists(p) else "-")
        cnt = "/".join(str(codes.count(x)) for x in "ABCD")
        cells, allv = [], {}
        for a in arms:
            v = []
            for d in sorted(glob.glob(os.path.join(cfg["runs_dir"], a, c, "rep*", "record.json"))):
                r = json.load(open(d)); v.append(ba(r))
                allv.setdefault(r["rep"], []).append(ba(r))
            cells.append(f"{np.mean(v):.2f}+-{np.std(v, ddof=1) if len(v) > 1 else 0:.2f} (n={len(v)})" if v else "-")
        per[c] = {k: float(np.mean(x)) for k, x in allv.items()}
        m = np.mean(list(per[c].values())) if per[c] else float("nan")
        print(f"{c:17s} {cnt:19s} " + "  ".join(f"{x:>30s}" for x in cells) + f"   {m:.2f}")
        print(f"{'':17s} codes by rep: {' '.join(codes)}")
    print("\nmean = per rule set, mean over the arms; invalid code = 0.25. Strategy codes: src/strategy_code.py")

    def perm(a, b, n=20000, seed=0):
        a, b = np.asarray(a), np.asarray(b); obs = a.mean() - b.mean(); z = np.r_[a, b]
        rng = np.random.default_rng(seed); c = 0
        for _ in range(n):
            rng.shuffle(z); c += abs(z[:len(a)].mean() - z[len(a):].mean()) >= abs(obs) - 1e-12
        return obs, c / n
    for x, y in (("C3_irrelevant", "C0p_policy_only"), ("C0p_policy_only", "C0_none"),
                 ("C3_irrelevant", "C3s_scrambled"), ("C3s_scrambled", "C0p_policy_only"),
                 ("C3s_scrambled", "C0_none"), ("C3n_offdomain", "C3s_scrambled"),
                 ("C3n_offdomain", "C0p_policy_only"), ("C3n_offdomain", "C0_none"),
                 ("C3k_offdomain_coherent", "C3_irrelevant")):
        if per.get(x) and per.get(y):
            d, p = perm(list(per[x].values()), list(per[y].values()))
            print(f"{x} - {y}: {d:+.3f}  (two-sided permutation p = {p:.3f}, rule sets {len(per[x])} vs {len(per[y])})")
    json.dump(per, open(os.path.join(cfg["runs_dir"], "context_controls_summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--conditions", default=",".join(NEW))
    ap.add_argument("--model", default="qwen2.5-32b", help="rule model (name in config)")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--no-compiler", action="store_true")
    ap.add_argument("--no-toolbox", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    base = os.path.dirname(os.path.abspath(a.config))
    for k in ("runs_dir", "corpus_dir", "data_dir"):
        cfg[k] = cfg[k] if os.path.isabs(cfg[k]) else os.path.join(base, cfg[k])
    if a.summary:
        return summary(cfg, a.model)
    mcfg = [m for m in cfg["models"] if m["name"] == a.model][0]
    llm = LLM(mcfg, os.path.join(cfg["runs_dir"], "_cache", mcfg["name"]))
    comp = None
    if cfg.get("compiler") and not a.no_compiler and cfg["compiler"] != a.model:
        c = [m for m in cfg["models"] if m["name"] == cfg["compiler"]][0]
        comp = (c, LLM(c, os.path.join(cfg["runs_dir"], "_cache", c["name"])))
    tb = None
    if cfg.get("toolbox_compiler") and not a.no_toolbox:
        c = [m for m in cfg["models"] if m["name"] == cfg["toolbox_compiler"]][0]
        tb = (c, LLM(c, os.path.join(cfg["runs_dir"], "_cache", c["name"])))

    conds = a.conditions.split(",")
    ctx = {}
    if "C0p_policy_only" in conds:
        ctx["C0p_policy_only"] = []
    if "C3s_scrambled" in conds:
        c3, src = c3_chunks(cfg, a.model)
        ctx["C3s_scrambled"] = scramble(c3)
        print(f"C3s: {len(c3)} C3 passages ({src}), words shuffled. First passage begins:\n  "
              + ctx["C3s_scrambled"][0]["text"][:160] + " ...", flush=True)
    if "C3n_offdomain" in conds or "C3k_offdomain_coherent" in conds:
        od = json.load(open(OFFDOMAIN))
        ctx["C3n_offdomain"] = scramble(od)
        ctx["C3k_offdomain_coherent"] = od
        print(f"C3n: {len(od)} off-domain passages, words shuffled. First passage begins:\n  "
              + ctx["C3n_offdomain"][0]["text"][:160] + " ...", flush=True)
    # lexical overlap with the relevant passages (C1), reported for the paper
    c1 = sorted(glob.glob(os.path.join(cfg["runs_dir"], a.model, "C1_open", "rep*", "context.json")))
    if c1:
        ref = json.load(open(c1[0]))
        c3, _ = c3_chunks(cfg, a.model)
        od = json.load(open(OFFDOMAIN))
        print(f"share of machinery / signal-processing terms among all words: C3 {lexical_overlap(c3, ref):.2f}, "
              f"off-domain {lexical_overlap(od, ref):.2f}", flush=True)
    repeats = a.repeats or cfg["repeats"]
    print(f"model={a.model}  conditions={conds}  repeats={repeats}  "
          f"compiler={comp[0]['name'] if comp else None}  toolbox={tb[0]['name'] if tb else None}", flush=True)
    for c in conds:
        _MODE["policy_only"] = (c == "C0p_policy_only")
        for rep in range(repeats):
            try:
                run_all.one_run(cfg, mcfg, c, rep, llm, ctx)
            except Exception:
                print(f"[{a.model}/{c}/rep{rep}] harness error:\n{traceback.format_exc()}", flush=True)
            for arm, tbx in ((comp, False), (tb, True)):
                if arm:
                    try:
                        run_all.compiled_run(cfg, mcfg, arm[0], c, rep, arm[1], toolbox=tbx)
                    except Exception:
                        print(f"[{c}/rep{rep} compiler {arm[0]['name']}{' tb' if tbx else ''}] harness error:\n"
                              f"{traceback.format_exc()}", flush=True)
    _MODE["policy_only"] = False
    print("\nDone. Table: python src/context_controls.py", a.config, "--summary")


if __name__ == "__main__":
    main()
