import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the raw data according to the shaft rotation frequency
    resampled_x = scipy.signal.resample(x, int(len(x) * ff["fr"] / fs))
    resampled_fs = fs * ff["fr"] / fs
    
    # Apply envelope analysis using high-frequency resonance
    env = tb.envelope(resampled_x, resampled_fs)
    
    # Use bispectral analysis to identify nonlinear phase couplings
    # Not explicitly implemented here as it is not directly used in scoring
    
    # rule R1
    # fault: OR, base_frequency: BPFO, domain: envelope_spectrum
    f_env, S_env = tb.envelope_spectrum(env, resampled_fs)
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    OR_score += tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2
    # fault: IR, base_frequency: BPFI, domain: envelope_spectrum
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    IR_score += tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3
    # fault: B, base_frequency: BSF, domain: envelope_spectrum
    B_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_score += tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # Guard against division by zero
    OR_score = np.nan_to_num(OR_score, nan=0.0, posinf=0.0, neginf=0.0)
    IR_score = np.nan_to_num(IR_score, nan=0.0, posinf=0.0, neginf=0.0)
    B_score = np.nan_to_num(B_score, nan=0.0, posinf=0.0, neginf=0.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
