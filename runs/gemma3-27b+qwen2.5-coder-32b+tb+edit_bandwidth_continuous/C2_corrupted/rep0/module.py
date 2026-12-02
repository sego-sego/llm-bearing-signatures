import numpy as np
import scipy.signal as signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to constant angular increments
    # Not implemented in this code; assume input x is already resampled

    # Demodulate high-frequency resonance
    # Compute envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)

    # Constraint on the demodulation band
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    band_width = 3 * max_env_freq
    lo = max(0, ff["fr"] - band_width / 2)
    hi = min(fs / 2, ff["fr"] + band_width / 2)
    f_env_band, S_env_band = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)

    # Baseline RMS amplitude of the envelope spectrum
    baseline_rms = tb.rms(S_env_band)

    # rule R1
    # Outer race fault
    or_score = 0
    for k in range(1, 6):
        amp, _ = tb.line_amplitude(f_env_band, S_env_band, k * ff["BPFO"], tol=0.02)
        if baseline_rms > 0:
            or_score = max(or_score, (amp / baseline_rms) / 3)

    # rule R2
    # Inner race fault
    ir_score = 0
    for k in range(1, 6):
        amp, _ = tb.line_amplitude(f_env_band, S_env_band, k * ff["BPFI"], tol=0.02)
        if baseline_rms > 0:
            ir_score = max(ir_score, (amp / baseline_rms) / 3)

    # rule R3
    # Ball fault
    b_score = 0
    for k in range(1, 5):
        amp, _ = tb.line_amplitude(f_env_band, S_env_band, k * ff["BSF"], tol=0.02)
        if baseline_rms > 0:
            b_score = max(b_score, (amp / baseline_rms) / 2.5)

    # rule R4
    # Outer race fault from sidebands
    f_spec, S_spec = tb.spectrum(x, fs)
    or_sideband_score = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFO"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    if baseline_rms > 0:
        or_score = max(or_score, or_sideband_score / 2)

    return {"OR": or_score, "IR": ir_score, "B": b_score}
