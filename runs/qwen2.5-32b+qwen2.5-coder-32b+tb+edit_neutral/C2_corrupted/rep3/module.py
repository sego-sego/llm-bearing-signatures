import numpy as np
import scipy.signal as sig
import scipy.fft as fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: step 1
    env = tb.envelope(x, fs)
    
    # rule preprocessing: step 2
    lo, hi, sk = tb.kurtogram_band(env, fs)
    env_bp = tb.bandpass(env, fs, lo, hi)
    
    # rule preprocessing: step 3
    f_env, S_env = tb.envelope_spectrum(env_bp, fs, prewhiten=True)
    
    # rule R1
    bpfo = ff["BPFO"]
    OR_score = tb.harmonic_snr(f_env, S_env, bpfo, n_harm=3, tol=0.02, bg_hz=8.0)
    OR_score = np.exp(OR_score) if OR_score > 0 else 0
    
    # rule R2
    bpfi = ff["BPFI"]
    IR_score = tb.harmonic_snr(f_env, S_env, bpfi, n_harm=3, tol=0.02, bg_hz=8.0)
    IR_score = np.exp(IR_score) if IR_score > 0 else 0
    
    # rule R3
    bsf = ff["BSF"]
    ftf = ff["FTF"]
    B_score = tb.sideband_snr(f_env, S_env, bsf, spacing=ftf, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = np.exp(B_score) if B_score > 0 else 0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
