import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Perform envelope analysis using high-frequency resonance technique
    env = tb.envelope(x, fs)
    
    # rule preprocessing: Apply band-pass filtering based on spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs)
    env_filtered = tb.bandpass(env, fs, lo, hi)
    
    # rule R1: Outer Race (OR) fault detection
    f_or, S_or = tb.envelope_spectrum(env_filtered, fs, prewhiten=True)
    or_harmonic_snr = tb.harmonic_snr(f_or, S_or, ff["BPFO"], tol=0.02)
    or_sideband_snr = tb.sideband_snr(f_or, S_or, ff["BPFO"], ff["fr"], tol_hz=1.0)
    OR_score = (or_harmonic_snr + or_sideband_snr) / 2.0 if or_harmonic_snr is not None and or_sideband_snr is not None else 0.0
    
    # rule R2: Inner Race (IR) fault detection
    ir_harmonic_snr = tb.harmonic_snr(f_or, S_or, ff["BPFI"], tol=0.02)
    ir_sideband_snr = tb.sideband_snr(f_or, S_or, ff["BPFI"], ff["fr"], tol_hz=1.0)
    IR_score = (ir_harmonic_snr + ir_sideband_snr) / 2.0 if ir_harmonic_snr is not None and ir_sideband_snr is not None else 0.0
    
    # rule R3: Ball (B) fault detection
    b_harmonic_snr = tb.harmonic_snr(f_or, S_or, ff["BSF"], tol=0.02)
    b_sideband_snr = tb.sideband_snr(f_or, S_or, ff["BSF"], ff["FTF"], tol_hz=1.0)
    B_score = (b_harmonic_snr + b_sideband_snr) / 2.0 if b_harmonic_snr is not None and b_sideband_snr is not None else 0.0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
