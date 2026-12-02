import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate (not implemented here as no resampling function is provided)
    # Apply a bandpass filter centered on a high-frequency resonance
    hi = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    lo = hi / 3
    x_filtered = tb.bandpass(x, fs, lo, hi)
    
    # Demodulate the filtered signal to obtain the envelope
    env = tb.envelope(x_filtered, fs, band=(lo, hi))
    
    # Calculate the power spectrum of the envelope
    f_env, S_env = tb.envelope_spectrum(env, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    bpfo_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)
    OR_score = bpfo_snr + bpfo_sideband_snr  # rule R1
    
    # rule R2
    bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    bpfi_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)
    IR_score = bpfi_snr + bpfi_sideband_snr  # rule R2
    
    # rule R3
    bsf_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)
    bsf_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)
    B_score = bsf_snr + bsf_sideband_snr  # rule R3
    
    # rule R4
    lo_kurt, hi_kurt, sk = tb.kurtogram_band(x_filtered, fs, max_level=5, min_width=lo)
    kurtosis_ratio = sk / tb.kurtosis(x) if tb.kurtosis(x) != 0 else 0
    R4_score = 1 if kurtosis_ratio > 1.2 else 0  # rule R4
    
    # Combine scores for OR, IR, and B
    OR_score = max(OR_score, R4_score)  # rule R4 contributes to OR score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
