"""Synthetic bearing signals with known ground truth, used as unit tests for generated code.

Deliberately uses a bearing geometry and speed unlike the evaluation data, so passing these
tests says nothing about memorised dataset specifics. Results are recorded as a diagnostic;
they are NOT used to filter generated modules (that would inject our own knowledge).
"""
import numpy as np

# Chosen so that BPFO, BPFI, 2*BSF and their first 3 harmonics are >= 12% apart
# (an earlier choice had 2*BSF within 0.3% of BPFO, which made OR/B indistinguishable).
SYN_GEOM = {"n": 12, "d": 0.50, "D": 1.80, "alpha_deg": 15.0}
SYN_RPM, SYN_FS = 1475.0, 12000


def true_frequencies(rpm, n, d, D, alpha_deg=0.0):
    fr = rpm / 60.0
    r = d / D * np.cos(np.radians(alpha_deg))
    bsf = D / (2 * d) * fr * (1 - r * r)
    return {"fr": fr, "FTF": fr / 2 * (1 - r), "BPFO": n / 2 * fr * (1 - r), "BPFI": n / 2 * fr * (1 + r),
            "BSF": bsf, "2BSF": 2 * bsf}


def signal(kind, seed, fs=SYN_FS, T=1.0, rpm=SYN_RPM, geom=SYN_GEOM, snr_db=-6.0):
    """kind in {"N","OR","IR","B"}. Impulsive fault train exciting a 3.2 kHz resonance,
    1% random jitter (slip), modulation by shaft (IR) or cage (B) frequency, plus shaft
    harmonics and broadband noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * T)) / fs
    f = true_frequencies(rpm, **geom)
    x = sum(a * np.sin(2 * np.pi * k * f["fr"] * t + rng.uniform(0, 2 * np.pi))
            for k, a in ((1, 1.0), (2, 0.5), (3, 0.3)))
    fault = np.zeros_like(t)
    if kind != "N":
        rate = {"OR": f["BPFO"], "IR": f["BPFI"], "B": f["2BSF"]}[kind]
        times, tk = [], rng.uniform(0, 1 / rate)
        while tk < T:
            times.append(tk)
            tk += (1 / rate) * (1 + 0.01 * rng.standard_normal())
        idx = (np.array(times) * fs).astype(int)
        idx = idx[idx < len(t)]
        imp = np.zeros_like(t)
        imp[idx] = 1.0
        if kind == "IR":
            imp *= 1 + 0.8 * np.cos(2 * np.pi * f["fr"] * t)
        if kind == "B":
            imp *= 1 + 0.8 * np.cos(2 * np.pi * f["FTF"] * t)
        tau = np.arange(int(0.004 * fs)) / fs
        ring = np.exp(-tau * 900) * np.sin(2 * np.pi * 3200 * tau)
        fault = np.convolve(imp, ring)[:len(t)]
        fault /= np.std(fault) + 1e-12
    noise = rng.standard_normal(len(t))
    if kind != "N":
        noise *= 10 ** (-snr_db / 20)  # fault-to-noise ratio snr_db
    return x * 0.3 + fault + noise, f


def make_ff(rpm, geom):
    """The frequency dict passed to generated code (scheme A). 2*BSF is deliberately not
    included: whether to look at BSF or 2*BSF is part of the knowledge under test."""
    f = true_frequencies(rpm, **geom)
    return {k: float(f[k]) for k in ("fr", "FTF", "BPFO", "BPFI", "BSF")}


def run_tests(score_fn, n_healthy=20, n_fault=6):
    """score_fn(x, fs, ff) -> {"OR","IR","B"}. Per fault type: pass if its own standardised
    score exceeds 3 and is the largest of the three in >= 80% of realisations.
    Also returns the confusion of decisions (N/OR/IR/B per true fault) and a behavioural
    race-swap flag: OR signals mostly classified IR and IR signals mostly classified OR."""
    ff = make_ff(SYN_RPM, SYN_GEOM)
    H = []
    for s in range(n_healthy):
        x, _ = signal("N", 10_000 + s)
        H.append(score_fn(x, SYN_FS, dict(ff)))
    mu = {k: np.mean([h[k] for h in H]) for k in ("OR", "IR", "B")}
    sd = {k: np.std([h[k] for h in H]) + 1e-9 for k in ("OR", "IR", "B")}
    out, conf = {}, {}
    for kind in ("OR", "IR", "B"):
        ok, zs, dec = 0, [], {"N": 0, "OR": 0, "IR": 0, "B": 0}
        for s in range(n_fault):
            x, _ = signal(kind, 20_000 + 100 * s + {"OR": 1, "IR": 2, "B": 3}[kind])
            sc = score_fn(x, SYN_FS, dict(ff))
            z = {k: (sc[k] - mu[k]) / sd[k] for k in ("OR", "IR", "B")}
            z = {k: (v if np.isfinite(v) else -np.inf) for k, v in z.items()}
            best = max(z, key=z.get)
            dec[best if z[best] > 3 else "N"] += 1
            zs.append(round(float(z[kind]), 2) if np.isfinite(z[kind]) else None)
            ok += int(bool(z[kind] > 3) and best == kind)
        out[kind] = {"pass": bool(ok / n_fault >= 0.8), "hit_rate": round(ok / n_fault, 2), "z_own": zs}
        conf[kind] = dec
    out["confusion"] = conf
    out["n_pass"] = int(sum(out[k]["pass"] for k in ("OR", "IR", "B")))
    out["behavioural_swap"] = bool(conf["OR"]["IR"] > n_fault / 2 and conf["IR"]["OR"] > n_fault / 2)
    return out
