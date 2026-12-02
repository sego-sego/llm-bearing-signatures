import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_resampled = scipy.signal.resample_poly(x, up=int(fs / ff["fr"]), down=int(fs))
    x_demodulated = tb.envelope(x_resampled, fs * (fs / ff["fr"]), band=(ff["BPFO"] - ff["fr"] / 2, ff["BPFO"] + ff["fr"] / 2))
    f_env, S_env = tb.envelope_spectrum(x_demodulated, fs * (fs / ff["fr"]), prewhiten=True)

    # rule R1
    OR_score = 0
    bpfo_snr = tb.line_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    if bpfo_snr[0] > 3:
        OR_score = bpfo_snr[0]

    # rule R2
    IR_score = 0
    bpfi_snr = tb.line_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    if bpfi_snr[0] > 3:
        IR_score = bpfi_snr[0]

    # rule R3
    B_score = 0
    bsf_snr = tb.line_snr(f_env, S_env, ff["BSF"], tol=0.02)
    if bsf_snr[0] > 2.5:
        B_score = bsf_snr[0]

    # rule R4
    f_spec, S_spec = tb.spectrum(x_resampled, fs * (fs / ff["fr"]))
    OR_sideband_score = tb.sideband_snr(f_spec, S_spec, ff["fr"], spacing=ff["BPFO"], tol_hz=1.0, bg_hz=4.0)
    if OR_sideband_score > 2:
        OR_score += OR_sideband_score

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
