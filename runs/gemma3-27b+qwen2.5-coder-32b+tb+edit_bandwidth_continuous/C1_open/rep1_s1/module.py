import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate (not implemented as no resampling factor is given)
    
    # Apply a bandpass filter centered on a high-frequency resonance
    hi = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    lo = hi / 10  # arbitrary low frequency for bandpass
    x_filtered = tb.bandpass(x, fs, lo, hi)
    
    # Demodulate the filtered signal to obtain the envelope
    envelope = tb.envelope(x_filtered, fs, band=(lo, hi))
    
    # Calculate the power spectrum of the envelope
    f_env, S_env = tb.envelope_spectrum(envelope, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    OR_BPFO_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    OR_BPFO_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_BPFO_snr + OR_BPFO_sideband_snr
    
    # rule R2
    IR_BPFI_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    IR_BPFI_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_BPFI_snr + IR_BPFI_sideband_snr
    
    # rule R3
    B_BSF_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)
    B_BSF_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0, bg_hz=4.0)
    B_score = B_BSF_snr + B_BSF_sideband_snr
    
    # rule R4
    _, S = tb.spectrum(x, fs)
    kurtosis_value = tb.kurtosis(S)
    lo, hi, _ = tb.kurtogram_band(x, fs, min_width=hi / 10)
    _, S_kurtosis_band = tb.spectrum(tb.bandpass(x, fs, lo, hi), fs)
    kurtosis_band_value = tb.kurtosis(S_kurtosis_band)
    kurtosis_increase = (kurtosis_band_value - kurtosis_value) / kurtosis_value if kurtosis_value != 0 else 0
    R4_score = kurtosis_increase
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
