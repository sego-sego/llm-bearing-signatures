import numpy as np
import scipy.fft as fft
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    f, S = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule preprocessing

    # Rule R1: Outer Race Fault Detection
    BPFO = ff["BPFO"]
    OR_score = tb.sideband_snr(f, S, BPFO, ff["fr"], n_harm=3, tol_hz=0.02 * BPFO)  # rule R1

    # Rule R2: Inner Race Fault Detection
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f, S, BPFI, ff["fr"], n_harm=3, tol_hz=0.02 * BPFI)  # rule R2

    # Rule R3: Ball Fault Detection
    BSF = ff["BSF"]
    B_score = tb.sideband_snr(f, S, BSF, ff["fr"], n_harm=3, tol_hz=0.02 * BSF)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
