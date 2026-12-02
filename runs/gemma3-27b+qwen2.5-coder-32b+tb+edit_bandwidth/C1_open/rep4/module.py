import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_hp = tb.highpass(x, fs, 1.0)  # High-pass filter to remove low-frequency noise and DC offset
    max_harmonic_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_bandwidth = 3 * max_harmonic_freq  # Ensure band is wide enough
    x_env = tb.envelope(x_hp, fs, band=(ff["fr"] - demod_bandwidth / 2, ff["fr"] + demod_bandwidth / 2))
    f_env, S_env = tb.envelope_spectrum(x_env, fs)
    rms_env = tb.rms(x_env)  # Calculate RMS value of the demodulated signal

    # rule R1
    bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    or_score = bpfo_snr if bpfo_snr >= 3 else 0  # Condition: amplitude at least 3 times RMS

    # rule R2
    bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    ir_score = bpfi_snr if bpfi_snr >= 3 else 0  # Condition: amplitude at least 3 times RMS

    # rule R3
    bsf_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)
    b_score = bsf_snr if bsf_snr >= 3 else 0  # Condition: amplitude at least 3 times RMS

    # rule R4
    rms_condition = 2 * rms_env
    or_score_rms = 1 if rms_env >= rms_condition else 0  # Condition: RMS at least 2 times baseline RMS
    ir_score_rms = 1 if rms_env >= rms_condition else 0  # Condition: RMS at least 2 times baseline RMS
    b_score_rms = 1 if rms_env >= rms_condition else 0  # Condition: RMS at least 2 times baseline RMS

    # Combine scores for OR and IR from R1 and R4
    or_score = max(or_score, or_score_rms)
    ir_score = max(ir_score, ir_score_rms)
    b_score = max(b_score, b_score_rms)

    return {"OR": or_score, "IR": ir_score, "B": b_score}
