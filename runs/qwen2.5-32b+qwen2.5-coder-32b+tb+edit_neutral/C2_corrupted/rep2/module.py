import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: band-pass filtering based on kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=5.0)
    x_bp = tb.bandpass(x, fs, lo, hi, order=4)
    
    # rule preprocessing: envelope analysis
    f_env, S_env = tb.envelope_spectrum(x_bp, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1: Outer Race (OR) fault
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sideband_score = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR = OR_score + OR_sideband_score
    
    # rule R2: Inner Race (IR) fault
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sideband_score = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR = IR_score + IR_sideband_score
    
    # rule R3: Ball (B) fault
    B_score = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_sideband_score = tb.sideband_snr(f_env, S_env, 2*ff["BSF"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B = B_score + B_sideband_score
    
    return {"OR": OR, "IR": IR, "B": B}
