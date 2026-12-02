import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate (not implemented here as no resampling function is provided)
    # Apply a bandpass filter centered on a high-frequency resonance
    hi = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    lo = hi / 3
    x_filtered = tb.bandpass(x, fs, lo, hi)
    
    # Demodulate the filtered signal to obtain the envelope
    env = tb.envelope(x_filtered, fs, band=(lo, hi))
    
    # Calculate the power spectrum of the envelope
    f_env, S_env = tb.envelope_spectrum(env, fs, band=(lo, hi), prewhiten=True)
    
    # Calculate the spectrum of the original signal for kurtosis analysis
    f, S = tb.spectrum(x, fs)
    
    # rule R1
    bpfo_snr, _ = tb.line_snr(f_env, S_env, ff["BPFO"])
    bpfo_sidebands = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"])
    OR_score = bpfo_snr + bpfo_sidebands
    
    # rule R2
    bpfi_snr, _ = tb.line_snr(f_env, S_env, ff["BPFI"])
    bpfi_sidebands = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"])
    IR_score = bpfi_snr + bpfi_sidebands
    
    # rule R3
    bsf_snr, _ = tb.line_snr(f_env, S_env, ff["BSF"])
    bsf_sidebands = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"])
    B_score = bsf_snr + bsf_sidebands
    
    # rule R4
    kurtosis_band = tb.kurtogram_band(x, fs, min_width=hi)[1]
    if isinstance(kurtosis_band, float):
        kurtosis_band = (0, fs / 2)  # Fallback to the whole spectrum if kurtosis_band is a float
    kurtosis_value = tb.kurtosis(tb.envelope(x, fs, band=kurtosis_band))
    kurtosis_baseline = tb.kurtosis(tb.envelope(x, fs, band=(0, fs / 2)))  # Assuming baseline is the whole spectrum
    kurtosis_increase = kurtosis_value / kurtosis_baseline if kurtosis_baseline != 0 else 0
    OR_score += 10 * (kurtosis_increase - 1) if kurtosis_increase > 1.2 else 0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
