"""Evaluate hand-written signature modules (e.g. reference/strategies/*.py) exactly as the
harness evaluates generated ones: contract + synthetic tests, CWRU with placebo.

usage: python src/eval_modules.py config.yaml reference/strategies/strategy_*.py
writes reference/strategies_results.json and prints a table.
"""
import json, os, subprocess, sys
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics


def main(cfg_path, modules):
    cfg = yaml.safe_load(open(cfg_path))
    base = os.path.dirname(os.path.abspath(cfg_path))
    data_dir = cfg["data_dir"] if os.path.isabs(cfg["data_dir"]) else os.path.join(base, cfg["data_dir"])
    runs = cfg["runs_dir"] if os.path.isabs(cfg["runs_dir"]) else os.path.join(base, cfg["runs_dir"])
    work = os.path.join(runs, "_eval_modules"); os.makedirs(work, exist_ok=True)
    res = {}
    for mod in modules:
        name = os.path.splitext(os.path.basename(mod))[0]
        r = {}
        for mode in ("validate", "cwru"):
            job = {"mode": mode, "module": os.path.abspath(mod), "data_dir": data_dir,
                   "cache_dir": os.path.join(runs, "_data_cache"), "out": os.path.join(work, f"{name}_{mode}.json"),
                   "mem_gb": cfg.get("mem_gb", 6)}
            jp = os.path.join(work, "job.json"); json.dump(job, open(jp, "w"))
            subprocess.run([sys.executable, "-I", os.path.join(HERE, "sandbox_runner.py"), jp], check=True)
            out = json.load(open(job["out"]))
            if mode == "validate":
                r["synthetic_pass"] = (out.get("synthetic") or {}).get("n_pass")
                r["contract_ok"] = out.get("contract_ok")
            else:
                ev = metrics.evaluate(out["rows"]); ev.pop("confusion", None); r.update(ev)
        res[name] = r
        print(f"{name:22s} syn={r.get('synthetic_pass')}  bal={r.get('bal_acc')}  placebo={r.get('placebo_bal_acc')}  "
              f"FA={r.get('false_alarm')}  IR/OR/B={r.get('recall_IR')}/{r.get('recall_OR')}/{r.get('recall_B')}", flush=True)
    out_path = os.path.join(os.path.dirname(os.path.abspath(modules[0])), "..", "strategies_results.json")
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
