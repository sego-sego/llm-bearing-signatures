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
    f, Pxx = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule step Compute the envelope spectrum

    # rule R1
    OR_score = tb.sideband_snr(f, Pxx, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFO"], bg_hz=4.0)  # rule R1
    OR_score = OR_score if math.isfinite(OR_score) else 0.0

    # rule R2
    IR_score = tb.sideband_snr(f, Pxx, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFI"], bg_hz=4.0)  # rule R2
    IR_score = IR_score if math.isfinite(IR_score) else 0.0

    # rule R3
    B_score = tb.sideband_snr(f, Pxx, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02*ff["BSF"], bg_hz=4.0)  # rule R3
    B_score = B_score if math.isfinite(B_score) else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
