import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Perform envelope analysis using high-frequency resonance technique
    env_full = tb.envelope(x, fs)
    
    # Apply band-pass filtering based on spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs)
    env_band = tb.envelope(x, fs, band=(lo, hi))
    
    # rule R1
    # Outer Race (OR) fault evidence
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    f, S_env = tb.envelope_spectrum(env_band, fs, prewhiten=True)
    OR_harmonic_snr = tb.harmonic_snr(f, S_env, BPFO, n_harm=3, tol=0.02)
    OR_sideband_snr = tb.sideband_snr(f, S_env, BPFO, fr, n_harm=3, tol_hz=1.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr if np.isfinite(OR_harmonic_snr) and np.isfinite(OR_sideband_snr) else 0.0
    
    # rule R2
    # Inner Race (IR) fault evidence
    BPFI = ff["BPFI"]
    IR_harmonic_snr = tb.harmonic_snr(f, S_env, BPFI, n_harm=3, tol=0.02)
    IR_sideband_snr = tb.sideband_snr(f, S_env, BPFI, fr, n_harm=3, tol_hz=1.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr if np.isfinite(IR_harmonic_snr) and np.isfinite(IR_sideband_snr) else 0.0
    
    # rule R3
    # Ball (B) fault evidence
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    B_harmonic_snr = tb.harmonic_snr(f, S_env, BSF, n_harm=3, tol=0.02)
    B_sideband_snr = tb.sideband_snr(f, S_env, BSF, FTF, n_harm=3, tol_hz=1.0)
    B_score = B_harmonic_snr + B_sideband_snr if np.isfinite(B_harmonic_snr) and np.isfinite(B_sideband_snr) else 0.0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
