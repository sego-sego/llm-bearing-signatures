import numpy as np
import scipy.signal as signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing steps
    # rule preprocessing
    x_resampled = tb.bandpass(x, fs, 0.5 * ff["fr"], 0.9 * fs / 2)  # Resample to constant angular increments
    x_demodulated = tb.envelope(x_resampled, fs, band=(ff["BPFO"] - 0.1 * ff["BPFO"], ff["BPFO"] + 0.1 * ff["BPFO"]))  # Demodulate high-frequency resonance
    f_env, S_env = tb.envelope_spectrum(x_resampled, fs, prewhiten=True)  # Compute envelope spectrum

    # Constraint on the demodulation band
    # rule preprocessing
    demod_band_width = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    x_demodulated = tb.bandpass(x_resampled, fs, demod_band_width / 2, fs / 2 - demod_band_width / 2)

    # Rule R1: Outer Race Fault
    # rule R1
    OR_score = 0
    for k in range(1, 6):
        amp, _ = tb.line_amplitude(f_env, S_env, k * ff["BPFO"], tol=0.02)
        baseline_rms = tb.rms(S_env)
        if amp > 3 * baseline_rms:
            OR_score += tb.sideband_snr(f_env, S_env, k * ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)

    # Rule R2: Inner Race Fault
    # rule R2
    IR_score = 0
    for k in range(1, 6):
        amp, _ = tb.line_amplitude(f_env, S_env, k * ff["BPFI"], tol=0.02)
        baseline_rms = tb.rms(S_env)
        if amp > 3 * baseline_rms:
            IR_score += tb.sideband_snr(f_env, S_env, k * ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)

    # Rule R3: Ball Fault
    # rule R3
    B_score = 0
    for k in range(1, 5):
        amp, _ = tb.line_amplitude(f_env, S_env, k * ff["BSF"], tol=0.02)
        baseline_rms = tb.rms(S_env)
        if amp > 2.5 * baseline_rms:
            B_score += tb.sideband_snr(f_env, S_env, k * ff["BSF"], ff["FTF"], tol_hz=0.02 * ff["BSF"], bg_hz=4.0)

    # Rule R4: Outer Race Fault (Alternative)
    # rule R4
    f, S = tb.spectrum(x_resampled, fs)
    OR_score_alt = 0
    for k in range(1, 6):
        amp, _ = tb.line_amplitude(f, S, k * ff["fr"], tol=0.02)
        if amp > 2 * tb.rms(S):
            OR_score_alt += tb.sideband_snr(f, S, k * ff["fr"], ff["BPFO"], tol_hz=0.02 * ff["fr"], bg_hz=4.0)
    OR_score = max(OR_score, OR_score_alt)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
