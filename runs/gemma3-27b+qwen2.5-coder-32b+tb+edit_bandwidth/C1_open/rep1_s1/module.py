import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate (not implemented as no speed variation data is provided)
    
    # Apply a bandpass filter centered on a high-frequency resonance
    lo = 0
    hi = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)  # rule preprocessing
    
    # Demodulate the filtered signal to obtain the envelope
    env = tb.envelope(x_filtered, fs, band=(lo, hi))  # rule preprocessing
    
    # Calculate the power spectrum of the envelope
    f_env, S_env = tb.envelope_spectrum(env, fs, band=(lo, hi), prewhiten=True)  # rule preprocessing
    
    # rule R1
    OR_peak, OR_freq = tb.line_amplitude(f_env, S_env, ff["BPFO"], tol=0.02)
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr if OR_peak > 3 * tb.line_amplitude(f_env, S_env, ff["BPFO"], tol=0.02)[0] else 0.0
    
    # rule R2
    IR_peak, IR_freq = tb.line_amplitude(f_env, S_env, ff["BPFI"], tol=0.02)
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr if IR_peak > 3 * tb.line_amplitude(f_env, S_env, ff["BPFI"], tol=0.02)[0] else 0.0
    
    # rule R3
    B_peak, B_freq = tb.line_amplitude(f_env, S_env, ff["BSF"], tol=0.02)
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = B_harmonic_snr + B_sideband_snr if B_peak > 3 * tb.line_amplitude(f_env, S_env, ff["BSF"], tol=0.02)[0] else 0.0
    
    # rule R4
    f, S = tb.spectrum(x_filtered, fs)
    kurtosis_value = tb.kurtosis(x_filtered)
    baseline_kurtosis = 3.0  # Assuming baseline kurtosis of Gaussian noise
    kurtosis_score = 1.0 if kurtosis_value > 1.2 * baseline_kurtosis else 0.0  # 20% increase
    
    # Combine scores for outer race, inner race, and ball faults
    OR_score = max(OR_score, kurtosis_score)  # Include kurtosis score in OR if higher
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
