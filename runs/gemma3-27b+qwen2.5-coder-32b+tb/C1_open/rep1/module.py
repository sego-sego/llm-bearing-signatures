import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate (not implemented as resampling is not specified)
    # Apply a bandpass filter centered on a high-frequency resonance
    x_bp = tb.bandpass(x, fs, 1000, 5000)  # Assuming a high-frequency resonance between 1000 and 5000 Hz

    # Demodulate the filtered signal to obtain the envelope
    env = tb.envelope(x_bp, fs, band=(ff["BPFO"]*0.98, ff["BPFO"]*1.02))  # Using BPFO as a reference for envelope band

    # Calculate the power spectrum of the envelope
    f_env, S_env = tb.envelope_spectrum(env, fs, prewhiten=True)

    # rule R1
    line_snr_OR, _ = tb.line_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    sideband_snr_OR = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = line_snr_OR * sideband_snr_OR if np.isfinite(line_snr_OR) and np.isfinite(sideband_snr_OR) else 0.0

    # rule R2
    line_snr_IR, _ = tb.line_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    sideband_snr_IR = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = line_snr_IR * sideband_snr_IR if np.isfinite(line_snr_IR) and np.isfinite(sideband_snr_IR) else 0.0

    # rule R3
    line_snr_B, _ = tb.line_snr(f_env, S_env, ff["BSF"], tol=0.02)
    sideband_snr_B = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = line_snr_B * sideband_snr_B if np.isfinite(line_snr_B) and np.isfinite(sideband_snr_B) else 0.0

    # rule R4
    f_spec, S_spec = tb.spectrum(x_bp, fs)
    kurtosis_value = tb.kurtosis(S_spec)
    kurtosis_threshold = kurtosis_value * 1.20  # 20% higher than baseline kurtosis
    kurtogram_band = tb.kurtogram_band(x_bp, fs, max_level=5, min_width=8.0)
    kurtosis_in_band = tb.kurtosis(S_spec[(f_spec >= kurtogram_band[0]) & (f_spec <= kurtogram_band[1])])
    R4_score = 1.0 if kurtosis_in_band > kurtosis_threshold else 0.0

    # Combine scores for each fault type
    OR_score = OR_score if np.isfinite(OR_score) else 0.0
    IR_score = IR_score if np.isfinite(IR_score) else 0.0
    B_score = B_score if np.isfinite(B_score) else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
