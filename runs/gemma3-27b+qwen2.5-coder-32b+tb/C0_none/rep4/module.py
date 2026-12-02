import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 10, fs/2-10)  # Filter data: remove high-frequency noise and aliasing
    v_rms = tb.rms(x_filtered)  # Calculate RMS velocity: convert acceleration to a more vibration-sensitive metric
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # Compute envelope spectrum: demodulate signal to reveal hidden modulation patterns
    f_spec, S_spec = tb.spectrum(x_filtered, fs)  # Compute FFT spectrum: identify dominant frequencies

    # rule R1
    bpfo = ff["BPFO"]
    bpfo_idx = np.argmin(np.abs(f_env - bpfo))
    amp_1x_bpfo = S_env[bpfo_idx]
    amp_2x_bpfo = S_env[np.argmin(np.abs(f_env - 2 * bpfo))]
    amp_3x_bpfo = S_env[np.argmin(np.abs(f_env - 3 * bpfo))]
    rms_env_bpfo = np.mean(S_env[np.abs(f_env - bpfo) < 0.05 * bpfo])  # rule tolerance
    score_or_env = (amp_1x_bpfo > 3 * rms_env_bpfo) + (amp_2x_bpfo > 3 * rms_env_bpfo) + (amp_3x_bpfo > 3 * rms_env_bpfo)

    # rule R2
    fr = ff["fr"]
    sidebands_fr_bpfo = tb.sideband_snr(f_spec, S_spec, fr, bpfo, n_harm=2, tol_hz=0.05 * bpfo)  # rule tolerance
    score_or_spec = sidebands_fr_bpfo > 2

    # rule R3
    bpfi = ff["BPFI"]
    bpfi_idx = np.argmin(np.abs(f_env - bpfi))
    amp_1x_bpfi = S_env[bpfi_idx]
    amp_2x_bpfi = S_env[np.argmin(np.abs(f_env - 2 * bpfi))]
    amp_3x_bpfi = S_env[np.argmin(np.abs(f_env - 3 * bpfi))]
    rms_env_bpfi = np.mean(S_env[np.abs(f_env - bpfi) < 0.05 * bpfi])  # rule tolerance
    score_ir_env = (amp_1x_bpfi > 3 * rms_env_bpfi) + (amp_2x_bpfi > 3 * rms_env_bpfi) + (amp_3x_bpfi > 3 * rms_env_bpfi)

    # rule R4
    sidebands_fr_bpfi = tb.sideband_snr(f_spec, S_spec, fr, bpfi, n_harm=2, tol_hz=0.05 * bpfi)  # rule tolerance
    score_ir_spec = sidebands_fr_bpfi > 2

    # rule R5
    bsf = ff["BSF"]
    bsf_idx = np.argmin(np.abs(f_env - bsf))
    amp_1x_bsf = S_env[bsf_idx]
    amp_2x_bsf = S_env[np.argmin(np.abs(f_env - 2 * bsf))]
    amp_3x_bsf = S_env[np.argmin(np.abs(f_env - 3 * bsf))]
    rms_env_bsf = np.mean(S_env[np.abs(f_env - bsf) < 0.05 * bsf])  # rule tolerance
    score_b_env = (amp_1x_bsf > 3 * rms_env_bsf) + (amp_2x_bsf > 3 * rms_env_bsf) + (amp_3x_bsf > 3 * rms_env_bsf)

    # rule R6
    bsf_2x = 2 * ff["BSF"]
    bsf_2x_idx = np.argmin(np.abs(f_spec - bsf_2x))
    amp_2x_bsf_spec = S_spec[bsf_2x_idx]
    rms_spec_bsf_2x = np.mean(S_spec[np.abs(f_spec - bsf_2x) < 0.05 * bsf_2x])  # rule tolerance
    score_b_spec = amp_2x_bsf_spec > 2 * rms_spec_bsf_2x

    return {"OR": score_or_env + score_or_spec, "IR": score_ir_env + score_ir_spec, "B": score_b_env + score_b_spec}
