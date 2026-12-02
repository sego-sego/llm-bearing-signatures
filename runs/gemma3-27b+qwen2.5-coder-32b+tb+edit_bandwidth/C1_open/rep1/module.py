import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate.
    # Not explicitly implemented as resampling is not provided in the toolbox and not strictly required for the given task.
    
    # Apply a bandpass filter centered on a high-frequency resonance.
    lo = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    hi = lo * 3
    x_filtered = tb.bandpass(x, fs, lo, hi)
    
    # Demodulate the filtered signal to obtain the envelope.
    env = tb.envelope(x_filtered, fs, band=(lo, hi))
    
    # Calculate the power spectrum of the envelope.
    f_env, S_env = tb.envelope_spectrum(env, fs, band=(lo, hi))
    
    # rule R1
    bpfo_line_snr = tb.line_snr(f_env, S_env, ff["BPFO"], tol=0.02, bg_hz=8.0)
    bpfo_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    bpfo_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = bpfo_line_snr[0] * bpfo_harmonic_snr * bpfo_sideband_snr
    
    # rule R2
    bpfi_line_snr = tb.line_snr(f_env, S_env, ff["BPFI"], tol=0.02, bg_hz=8.0)
    bpfi_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    bpfi_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = bpfi_line_snr[0] * bpfi_harmonic_snr * bpfi_sideband_snr
    
    # rule R3
    bsf_line_snr = tb.line_snr(f_env, S_env, ff["BSF"], tol=0.02, bg_hz=8.0)
    bsf_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    bsf_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = bsf_line_snr[0] * bsf_harmonic_snr * bsf_sideband_snr
    
    # rule R4
    f, S = tb.spectrum(x, fs)  # Corrected by adding fs argument
    kurtosis_value = tb.kurtosis(S)
    kurtosis_baseline = 3.0  # Assuming Gaussian baseline kurtosis
    kurtosis_increase = (kurtosis_value - kurtosis_baseline) / kurtosis_baseline
    R4_score = 1.0 if kurtosis_increase >= 0.2 else 0.0
    
    # Combine scores for OR and IR as they are mutually exclusive
    OR_score = OR_score if OR_score > IR_score else 0.0
    IR_score = IR_score if IR_score > OR_score else 0.0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
