import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Resample the signal at constant angular increments
    # Not resampling in this implementation as the input is already a segment of data
    
    # rule preprocessing: Apply band-pass filtering based on kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=8.0)
    x_kurt = tb.bandpass(x, fs, lo, hi, order=4)
    
    # rule preprocessing: Perform envelope analysis
    f_env, S_env = tb.envelope_spectrum(x_kurt, fs, prewhiten=True)
    
    # rule R1: Outer Race fault
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    OR_score = tb.sideband_snr(f_env, S_env, BPFO, fr, n_harm=3, tol_hz=int(0.02 * BPFO), bg_hz=8.0)
    
    # rule R2: Inner Race fault
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f_env, S_env, BPFI, fr, n_harm=3, tol_hz=int(0.02 * BPFI), bg_hz=8.0)
    
    # rule R3: Ball fault
    BSF = ff["BSF"]
    BSF_double = 2 * BSF
    B_score = tb.sideband_snr(f_env, S_env, BSF_double, fr, n_harm=3, tol_hz=int(0.02 * BSF_double), bg_hz=8.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
