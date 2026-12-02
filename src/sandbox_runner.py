"""Executes a generated module in a separate, resource-limited process.

usage (called by the harness, not by hand):
  python -I sandbox_runner.py <job.json>
job: {"mode": "validate" | "cwru", "module": path, "out": path, ...}
  validate: contract checks on random inputs + synthetic unit tests
  cwru    : scores for every CWRU segment with the true and the placebo geometry
The harness applies static_check.check() before ever starting this process.
"""
import importlib.util, json, math, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_module(path):
    spec = importlib.util.spec_from_file_location("generated_signatures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.score_segment


def safe_call(fn, x, fs, ff):
    try:
        out = fn(x, fs, dict(ff))
        return {k: (float(out[k]) if math.isfinite(float(out[k])) else float("nan")) for k in ("OR", "IR", "B")}, None
    except Exception as e:
        return {k: float("nan") for k in ("OR", "IR", "B")}, f"{type(e).__name__}: {e}"


def validate(fn):
    from synthetic import run_tests, make_ff
    rng = np.random.default_rng(0)
    rep = {"contract_ok": True, "errors": []}
    geoms = [{"n": 9, "d": 0.3126, "D": 1.537, "alpha_deg": 0.0}, {"n": 12, "d": 0.4, "D": 2.0, "alpha_deg": 10.0}]
    t_max = 0.0
    for L in (4096, 12000, 20480):
        for g in geoms:
            x = rng.standard_normal(L)
            t0 = time.time()
            try:
                out = fn(x, 12000.0, make_ff(1750.0, g))
            except Exception:
                rep["contract_ok"] = False
                rep["errors"].append(traceback.format_exc(limit=3)[-1500:])
                continue
            t_max = max(t_max, time.time() - t0)
            if not isinstance(out, dict) or set(out) < {"OR", "IR", "B"}:
                rep["contract_ok"] = False
                rep["errors"].append(f"score_segment must return a dict with keys OR, IR, B; got {type(out).__name__}: {str(out)[:200]}")
                continue
            bad = [k for k in ("OR", "IR", "B") if not np.isfinite(float(out[k]))]
            if bad:
                rep["contract_ok"] = False
                rep["errors"].append(f"non-finite scores for {bad} on white noise of length {L}")
    rep["max_seconds_per_call"] = round(t_max, 3)
    if t_max > 2.0:
        rep["contract_ok"] = False
        rep["errors"].append(f"too slow: {t_max:.2f} s per 1-s record (limit 0.5 s requested, 2 s enforced)")
    if rep["contract_ok"]:
        try:
            rep["synthetic"] = run_tests(lambda *a: safe_call(fn, *a)[0])
        except Exception:
            rep["synthetic"] = {"error": traceback.format_exc(limit=2)[-800:], "n_pass": 0}
    return rep


def cwru(fn, job):
    from cwru_data import segments, GEOM, GEOM_PLACEBO, FS
    from synthetic import make_ff
    X, meta = segments(job["data_dir"], job["cache_dir"])
    rows, n_err, first_err = [], 0, None
    for i in range(len(X)):
        rpm = float(meta["rpm"][i])
        s_true, e1 = safe_call(fn, X[i], float(FS), make_ff(rpm, GEOM))
        s_plc, e2 = safe_call(fn, X[i], float(FS), make_ff(rpm, GEOM_PLACEBO))
        for e in (e1, e2):
            if e:
                n_err += 1
                first_err = first_err or e
        rows.append({**{k: (meta[k][i].item() if hasattr(meta[k][i], "item") else meta[k][i]) for k in meta},
                     **{k: s_true[k] for k in s_true}, **{"plc_" + k: s_plc[k] for k in s_plc}})
    return {"rows": rows, "n_errors": n_err, "first_error": first_err}


def main(job_path):
    job = json.load(open(job_path))
    try:
        import resource
        mem = int(job.get("mem_gb", 4) * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except Exception:
        pass
    try:
        fn = load_module(job["module"])
        res = validate(fn) if job["mode"] == "validate" else cwru(fn, job)
    except Exception:
        res = {"contract_ok": False, "errors": [traceback.format_exc(limit=4)[-2000:]], "fatal": True}
    json.dump(res, open(job["out"], "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main(sys.argv[1])
