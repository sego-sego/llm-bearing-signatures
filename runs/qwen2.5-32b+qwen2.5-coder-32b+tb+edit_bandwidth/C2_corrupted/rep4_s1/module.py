import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    fr = ff["fr"]
    resampled_x = scipy.signal.resample_poly(x, int(fs / fr), fs)
    resampled_fs = fs / fr
    
    # rule constraint on demodulation band
    max_freq = max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_freq
    demod_band = (0, demod_band_width)
    
    # rule envelope analysis
    env = tb.envelope(resampled_x, resampled_fs, band=demod_band)
    
    # rule bispectral analysis
    _, S_env = tb.envelope_spectrum(resampled_x, resampled_fs, band=demod_band, prewhiten=True)
    
    # rule R1
    BPFO = ff["BPFO"]
    OR_score = tb.harmonic_snr(resampled_fs * np.arange(len(S_env)) / len(S_env), S_env, BPFO, tol=0.02) + \
               tb.sideband_snr(resampled_fs * np.arange(len(S_env)) / len(S_env), S_env, BPFO, fr, tol_hz=1.0)
    
    # rule R2
    BPFI = ff["BPFI"]
    IR_score = tb.harmonic_snr(resampled_fs * np.arange(len(S_env)) / len(S_env), S_env, BPFI, tol=0.02) + \
               tb.sideband_snr(resampled_fs * np.arange(len(S_env)) / len(S_env), S_env, BPFI, fr, tol_hz=1.0)
    
    # rule R3
    BSF = ff["BSF"]
    B_score = tb.harmonic_snr(resampled_fs * np.arange(len(S_env)) / len(S_env), S_env, BSF, tol=0.02) + \
              tb.sideband_snr(resampled_fs * np.arange(len(S_env)) / len(S_env), S_env, BSF, fr, tol_hz=1.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
