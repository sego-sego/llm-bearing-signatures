import numpy as np
import scipy.signal as signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 0, fs/2)
    rms_value = tb.rms(x_filtered)
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)

    # rule R1
    bpfo = ff["BPFO"]
    bpfo_harmonics_snr = tb.harmonic_snr(f_env, S_env, bpfo, n_harm=3, tol=0.02)
    OR_score = np.exp(bpfo_harmonics_snr) if bpfo_harmonics_snr > np.log(3) else 0

    # rule R2
    bpfi = ff["BPFI"]
    bpfi_harmonics_snr = tb.harmonic_snr(f_env, S_env, bpfi, n_harm=3, tol=0.02)
    IR_score = np.exp(bpfi_harmonics_snr) if bpfi_harmonics_snr > np.log(3) else 0

    # rule R3
    bsf = ff["BSF"]
    bsf_harmonics_snr = tb.harmonic_snr(f_env, S_env, bsf, n_harm=4, tol=0.02)
    B_score = np.exp(bsf_harmonics_snr) if bsf_harmonics_snr > np.log(3) else 0

    # rule R4
    f, S = tb.spectrum(x_filtered, fs)
    fr = ff["fr"]
    bpfo_sidebands_snr = tb.sideband_snr(f, S, fr, bpfo, n_harm=3, tol_hz=fs/len(x), bg_hz=4.0)
    OR_score += np.exp(bpfo_sidebands_snr) if bpfo_sidebands_snr > np.log(2) else 0

    # rule R5
    bpfi_sidebands_snr = tb.sideband_snr(f, S, fr, bpfi, n_harm=3, tol_hz=fs/len(x), bg_hz=4.0)
    IR_score += np.exp(bpfi_sidebands_snr) if bpfi_sidebands_snr > np.log(2) else 0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
