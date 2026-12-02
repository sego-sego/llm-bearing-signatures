import numpy as np
import scipy.signal as signal
import scipy.fft as fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the raw data according to the shaft rotation frequency
    resampled_x = tb.bandpass(x, fs, ff["fr"] * 0.5, ff["fr"] * 1.5, order=4)
    fs_res = fs

    # Apply envelope analysis using high-frequency resonance
    # Constraint on the demodulation band
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_env_freq
    demod_band = (max_env_freq, max_env_freq + demod_band_width)
    envelope = tb.envelope(resampled_x, fs_res, band=demod_band)

    # Use bispectral analysis to identify nonlinear phase couplings
    # Not directly used in scoring, but can be integrated for advanced analysis

    # rule R1
    f_env, S_env = tb.envelope_spectrum(envelope, fs_res)
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)

    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)

    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0) + \
              tb.sideband_snr(f_env, S_env, ff["BSF"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
