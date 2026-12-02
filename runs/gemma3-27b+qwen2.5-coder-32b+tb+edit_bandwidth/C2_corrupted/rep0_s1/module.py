import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    # Resample signal to constant angular increments
    # rule preprocessing
    resampled_x = x  # Placeholder for actual resampling logic if needed

    # Demodulate high-frequency resonance
    # rule preprocessing
    lo = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    hi = fs / 2
    demodulated_x = tb.bandpass(resampled_x, fs, lo, hi)

    # Compute envelope spectrum
    # rule preprocessing
    f_env, S_env = tb.envelope_spectrum(demodulated_x, fs, prewhiten=True)

    # Constraint on the demodulation band
    # rule preprocessing
    demod_lo = 3 * lo
    demod_hi = fs / 2
    demodulated_x = tb.bandpass(resampled_x, fs, demod_lo, demod_hi)
    f_env, S_env = tb.envelope_spectrum(demodulated_x, fs, prewhiten=True)

    # Rule R1: Outer Race Fault Detection
    # rule R1
    or_score = 0
    base_freq = ff["BPFO"]
    or_amplitude, _ = tb.line_amplitude(f_env, S_env, base_freq, tol=0.02)
    baseline_rms = tb.rms(S_env)
    if baseline_rms > 0:
        or_score = or_amplitude / baseline_rms if or_amplitude > 3 * baseline_rms else 0

    # Rule R2: Inner Race Fault Detection
    # rule R2
    ir_score = 0
    base_freq = ff["BPFI"]
    ir_amplitude, _ = tb.line_amplitude(f_env, S_env, base_freq, tol=0.02)
    if baseline_rms > 0:
        ir_score = ir_amplitude / baseline_rms if ir_amplitude > 3 * baseline_rms else 0

    # Rule R3: Ball Fault Detection
    # rule R3
    b_score = 0
    base_freq = ff["BSF"]
    b_amplitude, _ = tb.line_amplitude(f_env, S_env, base_freq, tol=0.02)
    if baseline_rms > 0:
        b_score = b_amplitude / baseline_rms if b_amplitude > 2.5 * baseline_rms else 0

    # Rule R4: Outer Race Fault Detection via Sidebands
    # rule R4
    f, S = tb.spectrum(resampled_x, fs)
    or_sideband_score = tb.sideband_snr(f, S, ff["fr"], ff["BPFO"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    or_sideband_score = or_sideband_score / tb.rms(S) if tb.rms(S) > 0 else 0
    or_score = max(or_score, or_sideband_score)

    return {"OR": or_score, "IR": ir_score, "B": b_score}
