import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_hp = tb.highpass(x, fs, 2 * ff["fr"])  # rule preprocessing step 1
    f_env, S_env = tb.envelope_spectrum(x_hp, fs, prewhiten=True)  # rule preprocessing step 2
    f_cep, C = tb.cepstrum(x_hp)  # rule preprocessing step 3

    # rule R1
    snr_or = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"])  # rule R1 evidence and modulation

    # rule R2
    snr_ir = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"])  # rule R2 evidence and modulation

    # rule R3
    snr_b = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=0.02 * ff["BSF"])  # rule R3 evidence and modulation

    return {"OR": snr_or, "IR": snr_ir, "B": snr_b}
