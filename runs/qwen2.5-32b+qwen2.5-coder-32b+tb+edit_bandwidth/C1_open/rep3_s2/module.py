import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    # Perform envelope analysis using high-frequency resonance technique
    env = tb.envelope(x, fs)  # rule preprocessing

    # Apply band-pass filtering based on spectral kurtosis
    lo_kurt, hi_kurt, sk = tb.kurtogram_band(env, fs, max_level=5)  # rule preprocessing

    # Constraint on the demodulation band
    max_mod_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    min_bandwidth = 3 * max_mod_freq  # rule preprocessing
    if hi_kurt - lo_kurt < min_bandwidth:
        lo = max(0, ff["fr"] - min_bandwidth / 2)
        hi = min(fs / 2, ff["fr"] + min_bandwidth / 2)
    else:
        lo, hi = lo_kurt, hi_kurt

    # Calculate envelope spectrum with the chosen band
    f_env, S_env = tb.envelope_spectrum(env, fs, band=(lo, hi), prewhiten=True)  # rule preprocessing

    # Rule R1: Outer Race (OR)
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)  # rule R1
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R1
    OR_score = OR_harmonic_snr + OR_sideband_snr  # rule R1

    # Rule R2: Inner Race (IR)
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)  # rule R2
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R2
    IR_score = IR_harmonic_snr + IR_sideband_snr  # rule R2

    # Rule R3: Ball Fault (B)
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02)  # rule R3
    B_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R3
    B_score = B_harmonic_snr + B_sideband_snr  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
