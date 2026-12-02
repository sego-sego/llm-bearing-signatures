import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_filtered = tb.highpass(x, fs, fc=5.0)  # rule preprocessing step 1
    rms_value = tb.rms(x_filtered)  # rule preprocessing step 2
    f, S = tb.spectrum(x_filtered, fs)  # rule preprocessing step 3
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule preprocessing step 4

    # rule R1
    BPFO = ff["BPFO"]
    OR_harmonic_snr_env = tb.harmonic_snr(f_env, S_env, BPFO, n_harm=3, tol=0.02, bg_hz=8.0)  # rule R1 evidence

    # rule R2
    BPFI = ff["BPFI"]
    IR_harmonic_snr_env = tb.harmonic_snr(f_env, S_env, BPFI, n_harm=3, tol=0.02, bg_hz=8.0)  # rule R2 evidence

    # rule R3
    BSF = ff["BSF"]
    B_harmonic_snr_env = tb.harmonic_snr(f_env, S_env, BSF, n_harm=4, tol=0.02, bg_hz=8.0)  # rule R3 evidence

    # rule R4
    fr = ff["fr"]
    OR_sideband_snr = tb.sideband_snr(f, S, fr, BPFO, n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R4 evidence

    # rule R5
    IR_sideband_snr = tb.sideband_snr(f, S, fr, BPFI, n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R5 evidence

    # return scores
    return {
        "OR": max(OR_harmonic_snr_env, OR_sideband_snr),
        "IR": max(IR_harmonic_snr_env, IR_sideband_snr),
        "B": B_harmonic_snr_env
    }
