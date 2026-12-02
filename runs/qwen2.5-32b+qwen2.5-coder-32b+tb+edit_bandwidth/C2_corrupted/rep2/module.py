import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing step 1
    # Angular domain transformation not explicitly implemented as per rule; assuming signal is already in correct domain
    
    # rule preprocessing step 2
    lo, hi, _ = tb.kurtogram_band(x, fs, min_width=3*(3*max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"]) + ff["fr"]))
    x_bp = tb.bandpass(x, fs, lo, hi)
    
    # rule preprocessing step 3
    env = tb.envelope(x_bp, fs)
    f_env, S_env = tb.envelope_spectrum(env, fs, prewhiten=True)
    
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], n_harm=3, tol=0.02) + tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
