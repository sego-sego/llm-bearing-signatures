import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    max_fault_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    min_band_width = 3 * max_fault_freq
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=min_band_width)
    lo, hi = max(lo, 0), min(hi, fs / 2)
    if hi - lo < min_band_width:
        lo, hi = max(ff["fr"] - min_band_width / 2, 0), min(ff["fr"] + min_band_width / 2, fs / 2)
    f_env, S_env = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)

    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)

    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)

    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
