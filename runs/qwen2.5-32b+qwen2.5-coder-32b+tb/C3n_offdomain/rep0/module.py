import numpy as np
import scipy.signal as signal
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
    # Preprocessing: Filter signal to remove noise and irrelevant frequencies
    x_filtered = tb.bandpass(x, fs, 0, 1000)  # rule preprocessing step 1

    # Preprocessing: Compute the envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule preprocessing step 2

    # Rule R1: Harmonics k*BPFO, k=1..3, sidebands spaced by fr
    OR_score = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFO"], bg_hz=8.0)  # rule R1

    # Rule R2: Harmonics k*BPFI, k=1..3, sidebands spaced by fr
    IR_score = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFI"], bg_hz=8.0)  # rule R2

    # Rule R3: Harmonics k*BSF, k=1..3, sidebands spaced by fr
    B_score = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BSF"], bg_hz=8.0)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
