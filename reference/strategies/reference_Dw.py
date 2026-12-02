"""Positive control: the frozen signatures from the CWRU feasibility check, in the harness
contract. Logic identical to cwru_check/signatures.py (sha256 a669f293...).
Scheme A (2026-11-30): frequencies come from the caller in `ff`."""
import numpy as np
from scipy.signal import hilbert

SWAP_RACES = False  # mock "model that followed the corrupted corpus" flips this to True


def _freqs(ff):
    f = {k: float(ff[k]) for k in ("fr", "FTF", "BPFO", "BPFI", "BSF")}
    f["2BSF"] = 2 * f["BSF"]
    if SWAP_RACES:
        f["BPFO"], f["BPFI"] = f["BPFI"], f["BPFO"]
    return f


def _env_spec(x, fs):  # rule P1 (cepstral pre-whitening), P2 (squared envelope)
    X = np.fft.fft(x - x.mean())
    y = np.real(np.fft.ifft(X / (np.abs(X) + 1e-12)))
    e = np.abs(hilbert(y)) ** 2
    e = e - e.mean()
    S = np.abs(np.fft.rfft(e * np.hanning(len(e)))) / len(e)
    return np.fft.rfftfreq(len(e), 1 / fs), S


def _snr(f, S, f0, tol=0.02, bg=8.0):  # rule P3 (slip tolerance)
    lo, hi = f0 * (1 - tol), f0 * (1 + tol)
    m = (f >= lo) & (f <= hi)
    if not m.any():
        return 1.0, f0
    k = int(np.argmax(np.where(m, S, -np.inf)))
    b = (f > f0 - bg - (hi - lo)) & (f < f0 + bg + (hi - lo)) & ~m
    ref = np.median(S[b]) if b.any() else np.median(S)
    return float(S[k] / (ref + 1e-15)), float(f[k])


def score_segment(x, fs, ff):
    x = np.asarray(x, float)
    f, S = _env_spec(x, fs)
    ff = _freqs(ff)
    l = lambda v: np.log(max(v, 1e-12))
    # rule R1: outer race - harmonics of BPFO
    s_or = np.mean([l(_snr(f, S, k * ff["BPFO"])[0]) for k in (1, 2, 3)])
    # rule R2: inner race - harmonics of BPFI with +-fr sidebands
    h, sb = [], []
    for k in (1, 2, 3):
        v, fk = _snr(f, S, k * ff["BPFI"])
        h.append(l(v))
        sb += [l(_snr(f, S, fk + ff["fr"], 0.005)[0]), l(_snr(f, S, fk - ff["fr"], 0.005)[0])]
    s_ir = np.mean(h) + 0.5 * np.mean(sb)
    # rule R3: ball - harmonics of 2*BSF with +-FTF sidebands, plus BSF line
    h, sb = [], []
    for k in (1, 2, 3):
        v, fk = _snr(f, S, k * ff["2BSF"])
        h.append(l(v))
        sb += [l(_snr(f, S, fk + ff["FTF"], 0.005, 4)[0]), l(_snr(f, S, fk - ff["FTF"], 0.005, 4)[0])]
    s_b = np.mean(h) + 0.25 * l(_snr(f, S, ff["BSF"])[0]) + 0.5 * np.mean(sb)
    return {"OR": float(s_or), "IR": float(s_ir), "B": float(s_b)}
