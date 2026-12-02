"""Strategy A: band-pass AROUND the fault frequencies, then envelope (the misconception
found in rules written without documents). Same scoring as B and D; only the band differs."""

import dsp_toolbox as tb


def _scores(f, S, ff):
    bsf2 = 2 * ff["BSF"]
    s_or = tb.harmonic_snr(f, S, ff["BPFO"])
    s_ir = tb.harmonic_snr(f, S, ff["BPFI"]) + 0.5 * tb.sideband_snr(f, S, ff["BPFI"], ff["fr"])
    s_b = tb.harmonic_snr(f, S, bsf2) + 0.5 * tb.sideband_snr(f, S, bsf2, ff["FTF"])
    return {"OR": s_or, "IR": s_ir, "B": s_b}


def score_segment(x, fs, ff):
    lo = 0.8 * min(ff["FTF"], ff["BSF"], ff["BPFO"])
    hi = 1.2 * 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"])
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi))
    return _scores(f, S, ff)
