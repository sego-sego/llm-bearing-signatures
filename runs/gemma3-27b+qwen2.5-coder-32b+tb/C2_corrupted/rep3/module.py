import numpy as np
import scipy.signal as sig
import scipy.fft as fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to constant angular increments
    x_resampled = tb.bandpass(x, fs, ff["fr"]*0.5, ff["BPFO"]*2)  # rule preprocessing step 1
    
    # Bandpass filter signal
    x_filtered = tb.bandpass(x_resampled, fs, ff["fr"]*0.5, ff["BPFO"]*2)  # rule preprocessing step 2
    
    # Generate envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule preprocessing step 3
    
    # Calculate spectral kurtosis
    kurt_band = tb.kurtogram_band(x_filtered, fs, max_level=5, min_width=ff["fr"]*0.5)  # rule preprocessing step 4
    lo_k, hi_k, sk = kurt_band
    
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)  # rule R1
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)  # rule R2
    
    # rule R3
    BSF_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02)  # rule R3
    
    # rule R4
    f_spec, S_spec = tb.spectrum(x_filtered, fs)
    OR_sideband_score = tb.sideband_snr(f_spec, S_spec, ff["fr"], spacing=ff["BPFO"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R4
    
    return {"OR": OR_score + OR_sideband_score, "IR": IR_score, "B": BSF_score}
