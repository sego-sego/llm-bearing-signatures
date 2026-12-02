import numpy as np
import scipy.signal
import math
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
    # Resample the signal at constant angular increments
    resampled_x = scipy.signal.resample_poly(x, int(fs / ff["fr"]), int(fs))
    resampled_fs = fs / ff["fr"]

    # Apply band-pass filtering based on kurtosis
    lo, hi, _ = tb.kurtogram_band(resampled_x, resampled_fs)
    bandpassed_x = tb.bandpass(resampled_x, resampled_fs, lo, hi)

    # Perform envelope analysis
    f_env, S_env = tb.envelope_spectrum(bandpassed_x, resampled_fs, prewhiten=True)

    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=0.1)
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=0.1)
    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["fr"], tol_hz=0.1)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
