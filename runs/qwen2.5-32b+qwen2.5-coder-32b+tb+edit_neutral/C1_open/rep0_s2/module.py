import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5)
    x_band = tb.bandpass(x, fs, lo, hi, order=4)
    env_spec_f, env_spec_S = tb.envelope_spectrum(x_band, fs, prewhiten=True)
    
    # rule R1
    fr = ff["fr"]
    BPFO = ff["BPFO"]
    OR_harmonic_snr = tb.harmonic_snr(env_spec_f, env_spec_S, BPFO, n_harm=3, tol=0.02)
    OR_sideband_snr = tb.sideband_snr(env_spec_f, env_spec_S, BPFO, fr, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr
    
    # rule R2
    BPFI = ff["BPFI"]
    IR_harmonic_snr = tb.harmonic_snr(env_spec_f, env_spec_S, BPFI, n_harm=3, tol=0.02)
    IR_sideband_snr = tb.sideband_snr(env_spec_f, env_spec_S, BPFI, fr, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr
    
    # rule R3
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    B_harmonic_snr = tb.harmonic_snr(env_spec_f, env_spec_S, 2*BSF, n_harm=3, tol=0.02)
    B_sideband_snr = tb.sideband_snr(env_spec_f, env_spec_S, 2*BSF, FTF, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = B_harmonic_snr + B_sideband_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
