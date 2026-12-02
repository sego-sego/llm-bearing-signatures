import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_hp = tb.highpass(x, fs, fc=1.0)  # rule 1: high-pass filter to remove low-frequency noise and DC offset
    f_env, S_env = tb.envelope_spectrum(x_hp, fs, prewhiten=True)  # rule 3: envelope spectrum
    rms_env = tb.rms(x_hp)  # rule 4: RMS value of the demodulated signal

    # rule R1: OR fault
    BPFO = ff["BPFO"]
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, BPFO, n_harm=3, tol=0.02)  # check BPFO and its harmonics
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, BPFO, ff["fr"], n_harm=3, tol_hz=0.02 * BPFO)  # check sidebands
    OR_score = max(OR_harmonic_snr, OR_sideband_snr)

    # rule R2: IR fault
    BPFI = ff["BPFI"]
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, BPFI, n_harm=3, tol=0.02)  # check BPFI and its harmonics
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, BPFI, ff["fr"], n_harm=3, tol_hz=0.02 * BPFI)  # check sidebands
    IR_score = max(IR_harmonic_snr, IR_sideband_snr)

    # rule R3: B fault
    BSF = ff["BSF"]
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, BSF, n_harm=3, tol=0.02)  # check BSF and its harmonics
    B_sideband_snr = tb.sideband_snr(f_env, S_env, BSF, ff["FTF"], n_harm=3, tol_hz=0.02 * BSF)  # check sidebands
    B_score = max(B_harmonic_snr, B_sideband_snr)

    # rule R4: OR fault (RMS-based)
    RMS_score = 1.0 if rms_env > 2 * tb.rms(x) else 0.0  # RMS value is at least 2 times the baseline RMS value

    return {"OR": max(OR_score, RMS_score), "IR": IR_score, "B": B_score}
