import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the signal at constant angular increments
    # (Not implemented here as it requires angular position data, assuming uniform sampling)
    
    # Apply band-pass filtering based on kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=3*(3*max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"]) + ff["fr"]))
    x_band = tb.bandpass(x, fs, lo, hi)
    
    # Perform envelope analysis
    f_env, S_env = tb.envelope_spectrum(x_band, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr
    
    # rule R2
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr
    
    # rule R3
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], n_harm=3, tol=0.02)
    B_sideband_snr = tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["fr"], n_harm=3, tol_hz=1.0)
    B_score = B_harmonic_snr + B_sideband_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
