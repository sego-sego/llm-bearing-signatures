import numpy as np
import scipy.signal as sig
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    """
    x  : 1-D numpy float array, one accelerometer record (about 1 s)
    fs : sampling rate, Hz (float)
    ff : dict of float, characteristic frequencies of this bearing at this speed, in Hz:
         ff["fr"]   shaft rotation frequency
         ff["FTF"]  fundamental train (cage) frequency
         ff["BPFO"] ball pass frequency, outer race
         ff["BPFI"] ball pass frequency, inner race
         ff["BSF"]  ball spin frequency
    returns dict {"OR": float, "IR": float, "B": float}
        each value is a fault-evidence score; larger means stronger evidence for that fault.
        Scores need not be calibrated: the caller standardises each score against
        healthy-machine records and declares a fault when a standardised score exceeds 3.
    """
    # rule preprocessing
    min_width = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=min_width)  # rule preprocessing
    band = (lo, hi)
    f_env, S_env = tb.envelope_spectrum(x, fs, band=band, prewhiten=True)  # rule preprocessing

    # rule R1
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)  # rule R1
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R1
    OR_score = OR_harmonic_snr + OR_sideband_snr  # rule R1

    # rule R2
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)  # rule R2
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R2
    IR_score = IR_harmonic_snr + IR_sideband_snr  # rule R2

    # rule R3
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02)  # rule R3
    B_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R3
    B_score = B_harmonic_snr + B_sideband_snr  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
