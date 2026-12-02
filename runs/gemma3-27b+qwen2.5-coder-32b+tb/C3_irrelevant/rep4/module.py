import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    x_bp = tb.bandpass(x, fs, 10, 2000)  # rule preprocessing
    rms_value = tb.rms(x_bp)  # rule preprocessing
    f_env, S_env = tb.envelope_spectrum(x_bp, fs, prewhiten=True)  # rule preprocessing

    # Rule R1: OR fault evidence based on BPFO harmonics in envelope spectrum
    bpfo_harmonics_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)  # rule R1
    OR_score = bpfo_harmonics_snr if bpfo_harmonics_snr > np.log(3) else 0  # rule R1

    # Rule R2: IR fault evidence based on BPFI harmonics in envelope spectrum
    bpfi_harmonics_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)  # rule R2
    IR_score = bpfi_harmonics_snr if bpfi_harmonics_snr > np.log(3) else 0  # rule R2

    # Rule R3: Ball fault evidence based on BSF harmonics in envelope spectrum
    bsf_harmonics_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=4, tol=0.02)  # rule R3
    B_score = bsf_harmonics_snr if bsf_harmonics_snr > np.log(3) else 0  # rule R3

    # Compute full spectrum for sidebands
    f_full, S_full = tb.spectrum(x_bp, fs)  # rule R4, R5

    # Rule R4: OR fault evidence based on sidebands at fr +/- BPFO in spectrum
    or_sidebands_snr = tb.sideband_snr(f_full, S_full, ff["fr"], ff["BPFO"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R4
    OR_score += or_sidebands_snr if or_sidebands_snr > np.log(2) else 0  # rule R4

    # Rule R5: IR fault evidence based on sidebands at fr +/- BPFI in spectrum
    ir_sidebands_snr = tb.sideband_snr(f_full, S_full, ff["fr"], ff["BPFI"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R5
    IR_score += ir_sidebands_snr if ir_sidebands_snr > np.log(2) else 0  # rule R5

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
