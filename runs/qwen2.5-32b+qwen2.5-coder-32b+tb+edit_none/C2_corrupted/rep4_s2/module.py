import numpy as np
import scipy.signal as signal
import scipy.fft as fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the raw data according to the shaft rotation frequency
    resampled_x = tb.bandpass(x, fs, ff["fr"] * 0.5, ff["fr"] * 1.5, order=4)  # rule 1
    # Apply envelope analysis using high-frequency resonance
    env = tb.envelope(resampled_x, fs, band=(ff["FTF"] * 0.5, ff["FTF"] * 1.5))  # rule 2
    # Use bispectral analysis to identify nonlinear phase couplings
    _, S_env = tb.envelope_spectrum(env, fs, prewhiten=True)  # rule 3

    # rule R1
    OR_score = tb.harmonic_snr(S_env[0], S_env[1], ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)  # rule R1

    # rule R2
    IR_score = tb.harmonic_snr(S_env[0], S_env[1], ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)  # rule R2

    # rule R3
    B_score = tb.harmonic_snr(S_env[0], S_env[1], ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
