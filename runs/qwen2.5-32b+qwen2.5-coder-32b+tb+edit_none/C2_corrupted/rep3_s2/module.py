import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing step 1: Perform envelope analysis using high-frequency resonance technique
    env = tb.envelope(x, fs)
    
    # rule preprocessing step 2: Apply band-pass filtering using spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(env, fs, max_level=5)
    bp_env = tb.bandpass(env, fs, lo, hi)
    
    # rule preprocessing step 3: Generate envelope spectrum using Hilbert transform
    f, S = tb.envelope_spectrum(bp_env, fs, prewhiten=True)
    
    # rule R1: Outer Race fault detection
    or_score = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    or_sideband_score = tb.sideband_snr(f, S, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR = max(or_score, or_sideband_score) if not np.isnan(or_score) and not np.isnan(or_sideband_score) else 0.0
    
    # rule R2: Inner Race fault detection
    ir_score = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    ir_sideband_score = tb.sideband_snr(f, S, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR = max(ir_score, ir_sideband_score) if not np.isnan(ir_score) and not np.isnan(ir_sideband_score) else 0.0
    
    # rule R3: Ball fault detection
    b_score = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    b_sideband_score = tb.sideband_snr(f, S, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B = max(b_score, b_sideband_score) if not np.isnan(b_score) and not np.isnan(b_sideband_score) else 0.0
    
    return {"OR": OR, "IR": IR, "B": B}
