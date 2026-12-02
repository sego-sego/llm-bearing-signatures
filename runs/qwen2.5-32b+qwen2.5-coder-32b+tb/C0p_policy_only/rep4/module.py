import numpy as np
import scipy.fft as fft
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    f, Pxx = tb.spectrum(x, fs)  # Compute the power spectrum
    env_f, env_Pxx = tb.envelope_spectrum(x, fs, prewhiten=True)  # Compute the envelope spectrum

    # rule R1
    BPFO = ff["BPFO"]
    BPFO_idx = np.argmin(np.abs(env_f - BPFO))
    OR_score = tb.harmonic_snr(env_f, env_Pxx, BPFO, tol=0.02)  # rule R1

    # rule R2
    BPFI = ff["BPFI"]
    BPFI_idx = np.argmin(np.abs(env_f - BPFI))
    IR_score = tb.harmonic_snr(env_f, env_Pxx, BPFI, tol=0.02)  # rule R2

    # rule R3
    BSF = ff["BSF"]
    fr = ff["fr"]
    BSF_idx = np.argmin(np.abs(f - BSF))
    B_score = tb.sideband_snr(f, Pxx, BSF, fr, tol_hz=1.0, bg_hz=4.0)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
