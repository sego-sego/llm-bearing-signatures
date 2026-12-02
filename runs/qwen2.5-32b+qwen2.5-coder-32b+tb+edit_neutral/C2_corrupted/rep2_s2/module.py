import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the signal at constant angular increments
    # (Not implemented here as it requires knowledge of angular position)
    
    # Apply band-pass filtering based on kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)
    
    # Perform envelope analysis
    env_spec, env_amp = tb.envelope_spectrum(x_filtered, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    bpfo = ff["BPFO"]
    or_score = tb.harmonic_snr(env_spec, env_amp, bpfo, n_harm=3, tol=0.02, bg_hz=8.0)
    or_score = np.nan_to_num(or_score, nan=0.0, posinf=0.0, neginf=0.0)  # Ensure finite value
    
    # rule R2
    bpfi = ff["BPFI"]
    ir_score = tb.harmonic_snr(env_spec, env_amp, bpfi, n_harm=3, tol=0.02, bg_hz=8.0)
    ir_score = np.nan_to_num(ir_score, nan=0.0, posinf=0.0, neginf=0.0)  # Ensure finite value
    
    # rule R3
    bsf = ff["BSF"]
    b_score = tb.harmonic_snr(env_spec, env_amp, 2*bsf, n_harm=3, tol=0.02, bg_hz=8.0)
    b_score = np.nan_to_num(b_score, nan=0.0, posinf=0.0, neginf=0.0)  # Ensure finite value
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
