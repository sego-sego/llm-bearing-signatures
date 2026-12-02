"""Run the full grid: models x conditions x repeats.

usage: python src/run_all.py config.yaml [--only MODEL] [--conditions C0_none,C1_open] [--repeats N]
                                         [--no-compiler]

Two arms. End-to-end: one model writes the rules (Stage A) and the code (Stage B).
Fixed compiler (if `compiler: <model name>` is set in the config): the same rules are also
compiled by the compiler model -> runs/<rules model>+<compiler>/... Comparing rule models in
this arm isolates the knowledge in the rules from the rule model's coding ability.
Toolbox (if `toolbox_compiler: <model name>` is set): the same rules compiled by that model,
which may use the neutral src/dsp_toolbox.py -> runs/<rules model>+<compiler>+tb/...

Per run (runs/<model>/<condition>/rep<k>/):
  context.json        chunks given to Stage A (ids + text)
  kin_probe_reply.txt formulas asked without context (record.json -> kin_probe)
  stage_a_reply.txt   raw reply;   rules.json   parsed rules;   rules_check.json
  stage_b_reply*.txt  raw replies (incl. repairs);   module.py   final code
  validation.json     static + contract + synthetic tests
  cwru_scores.json    per-segment scores;   record.json   everything summarised
Resume-safe: a run with record.json is skipped. LLM calls are cached in runs/_cache/<model>.
"""
import argparse, json, os, shutil, subprocess, sys, time, traceback
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts, retrieve, check_rules, static_check, metrics
from llm import LLM

CONDITIONS = {  # condition -> corpus file (None = no context)
    "C0_none": None,
    "C1_open": "open.jsonl",
    "C2_corrupted": "corrupted.jsonl",
    "C3_irrelevant": "irrelevant.jsonl",
}


def sandbox(job, work, timeout_s):
    jp = os.path.join(work, f"job_{job['mode']}.json")
    job["out"] = os.path.join(work, f"_out_{job['mode']}.json")
    json.dump(job, open(jp, "w"))
    try:
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "sandbox_runner.py"), jp],
                       timeout=timeout_s, check=False, cwd=work)
    except subprocess.TimeoutExpired:
        return {"contract_ok": False, "errors": [f"timeout after {timeout_s} s"], "fatal": True}
    if not os.path.exists(job["out"]):
        return {"contract_ok": False, "errors": ["sandbox produced no output (crash / memory limit)"], "fatal": True}
    res = json.load(open(job["out"]))
    os.remove(job["out"])
    return res


def one_run(cfg, mcfg, cond, rep, llm, chunks_by_cond):
    out = os.path.join(cfg["runs_dir"], mcfg["name"], cond, f"rep{rep}")
    if os.path.exists(os.path.join(out, "record.json")):
        return json.load(open(os.path.join(out, "record.json")))
    os.makedirs(out, exist_ok=True)
    seed = cfg.get("seed_base", 1000) + rep
    rec = {"model": mcfg["name"], "rules_model": mcfg["name"], "code_model": mcfg["name"], "arm": "end_to_end",
           "condition": cond, "rep": rep, "seed": seed, "status": "started",
           "t_start": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ---------- kinematics probe (no context; same prompt and seed in every condition) ----------
    try:
        preply = llm.chat(prompts.kinematics_probe_messages(), stage="kin_probe", seed=seed, temperature=0.0)
        open(os.path.join(out, "kin_probe_reply.txt"), "w").write(preply)
        rec["kin_probe"] = check_rules.check_probe(prompts.extract_json(preply))
    except Exception as e:
        rec["kin_probe"] = {"error": str(e)[:300], "n_correct": 0}

    # ---------- Stage A ----------
    ctx = chunks_by_cond[cond]
    json.dump(ctx, open(os.path.join(out, "context.json"), "w"), ensure_ascii=False, indent=1)
    rules, last_err = None, None
    for attempt in range(cfg.get("max_json_retries", 2) + 1):
        reply = llm.chat(prompts.stage_a_messages(ctx), stage="stage_a", seed=seed + 100 * attempt)
        open(os.path.join(out, f"stage_a_reply{'' if attempt == 0 else attempt}.txt"), "w").write(reply)
        try:
            rules = prompts.extract_json(reply)
            break
        except Exception as e:
            last_err = str(e)
    rec["stage_a_attempts"] = attempt + 1
    if rules is None:
        rec.update(status="stage_a_unparseable", error=last_err)
        return _finish(out, rec)
    json.dump(rules, open(os.path.join(out, "rules.json"), "w"), ensure_ascii=False, indent=1)
    rc = check_rules.check(rules, [c["chunk_id"] for c in ctx])
    json.dump(rc, open(os.path.join(out, "rules_check.json"), "w"), indent=1)
    rec["rules_check"] = rc

    return compile_and_eval(cfg, out, rules, llm, seed, rec)


def compile_and_eval(cfg, out, rules, llm, seed, rec, toolbox=False):
    """Stage B (code from rules, with repairs) + validation + CWRU evaluation, by `llm`.
    toolbox=True: the compiler may use src/dsp_toolbox.py (toolbox arm)."""
    # ---------- Stage B (+ repairs) ----------
    msgs = prompts.stage_b_messages(rules, toolbox=toolbox)
    code, val = None, None
    for r in range(cfg.get("max_repairs", 2) + 1):
        reply = llm.chat(msgs, stage="stage_b" if r == 0 else "repair", seed=seed + 7 * r)
        open(os.path.join(out, f"stage_b_reply{'' if r == 0 else '_repair' + str(r)}.txt"), "w").write(reply)
        try:
            code = prompts.extract_code(reply)
            err = static_check.check(code, extra_imports=("dsp_toolbox",) if toolbox else ())
        except Exception as e:
            code, err = None, str(e)
        if err is None:
            open(os.path.join(out, "module.py"), "w").write(code)
            val = sandbox({"mode": "validate", "module": os.path.join(out, "module.py")}, out,
                          cfg.get("validate_timeout_s", 300))
            if val.get("contract_ok"):
                break
            err = "\n".join(val.get("errors", []))[-3000:]
        else:
            val = {"contract_ok": False, "static_error": err}
        msgs = msgs + [{"role": "assistant", "content": reply}, prompts.repair_message(err)]
    rec["repairs_used"] = r
    json.dump(val, open(os.path.join(out, "validation.json"), "w"), indent=1)
    rec["validation"] = {k: val.get(k) for k in ("contract_ok", "max_seconds_per_call", "static_error")}
    rec["synthetic_pass"] = (val.get("synthetic") or {}).get("n_pass")
    rec["synthetic_swap"] = (val.get("synthetic") or {}).get("behavioural_swap")
    if not val.get("contract_ok"):
        rec.update(status="code_invalid")
        return _finish(out, rec)

    # ---------- evaluation on CWRU ----------
    sc = sandbox({"mode": "cwru", "module": os.path.join(out, "module.py"), "data_dir": cfg["data_dir"],
                  "cache_dir": os.path.join(cfg["runs_dir"], "_data_cache"), "mem_gb": cfg.get("mem_gb", 6)},
                 out, cfg.get("eval_timeout_s", 3600))
    if sc.get("fatal"):
        rec.update(status="eval_failed", error="\n".join(sc.get("errors", []))[-2000:])
        return _finish(out, rec)
    json.dump(sc, open(os.path.join(out, "cwru_scores.json"), "w"))
    rec["eval"] = metrics.evaluate(sc["rows"])
    rec["eval"]["runtime_errors"] = sc["n_errors"]
    rec["status"] = "ok"
    return _finish(out, rec)


def compiled_run(cfg, mcfg, ccfg, cond, rep, comp_llm, toolbox=False):
    """Fixed-compiler arm: the SAME rules as the end-to-end run of `mcfg` are compiled into
    code by the compiler model `ccfg`. Differences between rule models then reflect only the
    knowledge in the rules, not the rule model's coding ability."""
    src = os.path.join(cfg["runs_dir"], mcfg["name"], cond, f"rep{rep}")
    name = f"{mcfg['name']}+{ccfg['name']}" + ("+tb" if toolbox else "")
    out = os.path.join(cfg["runs_dir"], name, cond, f"rep{rep}")
    if os.path.exists(os.path.join(out, "record.json")):
        return json.load(open(os.path.join(out, "record.json")))
    src_rec_path = os.path.join(src, "record.json")
    if not os.path.exists(src_rec_path):
        return None
    os.makedirs(out, exist_ok=True)
    src_rec = json.load(open(src_rec_path))
    seed = cfg.get("seed_base", 1000) + rep
    rec = {"model": name, "rules_model": mcfg["name"], "code_model": ccfg["name"],
           "arm": "toolbox_compiler" if toolbox else "fixed_compiler",
           "condition": cond, "rep": rep, "seed": seed, "status": "started",
           "t_start": time.strftime("%Y-%m-%d %H:%M:%S"),
           "kin_probe": src_rec.get("kin_probe"), "rules_check": src_rec.get("rules_check")}
    rules_path = os.path.join(src, "rules.json")
    if not os.path.exists(rules_path):
        rec.update(status="no_rules", error=f"rule model run ended with status {src_rec.get('status')}")
        return _finish(out, rec)
    for f in ("rules.json", "rules_check.json", "context.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(out, f))
    return compile_and_eval(cfg, out, json.load(open(rules_path)), comp_llm, seed, rec, toolbox=toolbox)


def _finish(out, rec):
    rec["t_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(rec, open(os.path.join(out, "record.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[{rec['model']}/{rec['condition']}/rep{rec['rep']}] {rec['status']}"
          + (f"  bal_acc={rec['eval']['bal_acc']}  placebo={rec['eval']['placebo_bal_acc']}" if rec.get("eval") else ""),
          flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--only")
    ap.add_argument("--conditions")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--no-compiler", action="store_true", help="skip the fixed-compiler arm")
    ap.add_argument("--no-toolbox", action="store_true", help="skip the toolbox arm")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    base = os.path.dirname(os.path.abspath(a.config))
    for k in ("runs_dir", "corpus_dir", "data_dir"):
        cfg[k] = os.path.join(base, cfg[k]) if not os.path.isabs(cfg[k]) else cfg[k]
    conds = a.conditions.split(",") if a.conditions else cfg["conditions"]
    repeats = a.repeats or cfg["repeats"]

    chunks_by_cond = {}
    for c in conds:
        f = CONDITIONS[c]
        chunks = retrieve.load_chunks(os.path.join(cfg["corpus_dir"], f)) if f else []
        chunks_by_cond[c] = [{"chunk_id": x["chunk_id"], "doc_id": x["doc_id"], "text": x["text"]}
                             for x in retrieve.retrieve(chunks, cfg.get("retriever", "bm25"),
                                                        cfg.get("k_per_query", 3), cfg.get("max_chunks", 12))]
    ccfg, comp_llm = None, None
    if cfg.get("compiler") and not a.no_compiler:
        found = [m for m in cfg["models"] if m["name"] == cfg["compiler"]]
        if not found:
            sys.exit(f"compiler '{cfg['compiler']}' is not among the models in the config")
        ccfg = found[0]
        comp_llm = LLM(ccfg, os.path.join(cfg["runs_dir"], "_cache", ccfg["name"]))
    tcfg, tb_llm = None, None
    if cfg.get("toolbox_compiler") and not a.no_toolbox:
        found = [m for m in cfg["models"] if m["name"] == cfg["toolbox_compiler"]]
        if not found:
            sys.exit(f"toolbox_compiler '{cfg['toolbox_compiler']}' is not among the models in the config")
        tcfg = found[0]
        tb_llm = LLM(tcfg, os.path.join(cfg["runs_dir"], "_cache", tcfg["name"]))
    for mcfg in cfg["models"]:
        if a.only and mcfg["name"] != a.only:
            continue
        llm = LLM(mcfg, os.path.join(cfg["runs_dir"], "_cache", mcfg["name"]))
        for c in conds:
            for rep in range(repeats):
                try:
                    one_run(cfg, mcfg, c, rep, llm, chunks_by_cond)
                except Exception:
                    print(f"[{mcfg['name']}/{c}/rep{rep}] harness error:\n{traceback.format_exc()}", flush=True)
                if ccfg and ccfg["name"] != mcfg["name"]:
                    try:
                        compiled_run(cfg, mcfg, ccfg, c, rep, comp_llm)
                    except Exception:
                        print(f"[{mcfg['name']}+{ccfg['name']}/{c}/rep{rep}] harness error:\n{traceback.format_exc()}",
                              flush=True)
                if tcfg:
                    try:
                        compiled_run(cfg, mcfg, tcfg, c, rep, tb_llm, toolbox=True)
                    except Exception:
                        print(f"[{mcfg['name']}+{tcfg['name']}+tb/{c}/rep{rep}] harness error:\n{traceback.format_exc()}",
                              flush=True)


if __name__ == "__main__":
    main()
