"""Strategy B with a minimum band width of 1500 Hz (about three times the highest fault
frequency of interest incl. harmonics and sidebands): demodulation band at a high-frequency resonance, selected by spectral
kurtosis (kurtogram), then envelope (the expert recipe taken from the documents)."""

import dsp_toolbox as tb


def _scores(f, S, ff):
    bsf2 = 2 * ff["BSF"]
    s_or = tb.harmonic_snr(f, S, ff["BPFO"])
    s_ir = tb.harmonic_snr(f, S, ff["BPFI"]) + 0.5 * tb.sideband_snr(f, S, ff["BPFI"], ff["fr"])
    s_b = tb.harmonic_snr(f, S, bsf2) + 0.5 * tb.sideband_snr(f, S, bsf2, ff["FTF"])
    return {"OR": s_or, "IR": s_ir, "B": s_b}


def score_segment(x, fs, ff):
    lo, hi, _ = tb.kurtogram_band(x, fs, min_width=1500)
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi))
    return _scores(f, S, ff)
