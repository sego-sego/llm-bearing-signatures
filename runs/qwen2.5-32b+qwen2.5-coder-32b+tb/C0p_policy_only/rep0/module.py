import numpy as np
import scipy.fft as fft
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule preprocessing

    # Rule R1: Outer Race Fault
    OR_score = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFO"], bg_hz=4.0)  # rule R1
    OR_score = np.exp(OR_score) if OR_score > 0 else 0  # Convert log SNR to linear scale

    # Rule R2: Inner Race Fault
    IR_score = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFI"], bg_hz=4.0)  # rule R2
    IR_score = np.exp(IR_score) if IR_score > 0 else 0  # Convert log SNR to linear scale

    # Rule R3: Ball Fault
    B_score = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BSF"], bg_hz=4.0)  # rule R3
    B_score = np.exp(B_score) if B_score > 0 else 0  # Convert log SNR to linear scale

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
