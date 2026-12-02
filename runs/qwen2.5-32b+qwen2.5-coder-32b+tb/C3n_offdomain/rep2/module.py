import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing step 1
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # rule preprocessing step 2
    kurtosis_val = tb.kurtosis(x)
    
    # rule preprocessing step 3
    f_spec, S_spec = tb.spectrum(x, fs)
    
    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    snr_OR = tb.sideband_snr(f_env, S_env, BPFO, fr, n_harm=3, tol_hz=0.02 * BPFO, bg_hz=8.0)
    score_OR = snr_OR if snr_OR > 0 else 0.0
    
    # rule R2
    BPFI = ff["BPFI"]
    snr_IR = tb.sideband_snr(f_env, S_env, BPFI, fr, n_harm=3, tol_hz=0.02 * BPFI, bg_hz=8.0)
    score_IR = snr_IR if snr_IR > 0 else 0.0
    
    # rule R3
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    snr_B1 = tb.sideband_snr(f_spec, S_spec, BSF, FTF, n_harm=3, tol_hz=0.02 * BSF, bg_hz=8.0)
    score_B1 = snr_B1 if snr_B1 > 0 else 0.0
    
    # rule R4
    BSF2 = 2 * BSF
    snr_B2 = tb.sideband_snr(f_spec, S_spec, BSF2, FTF, n_harm=3, tol_hz=0.02 * BSF2, bg_hz=8.0)
    score_B2 = snr_B2 if snr_B2 > 0 else 0.0
    
    # rule R5
    kurtosis_baseline = 3.0  # Gaussian kurtosis
    score_all = kurtosis_val if kurtosis_val > 2 * kurtosis_baseline else 0.0
    
    # rule R3 and R4 combined score
    score_B = max(score_B1, score_B2)
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
