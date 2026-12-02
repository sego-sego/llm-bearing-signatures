import numpy as np
import scipy.signal as spsig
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
    # Preprocessing: Apply band-pass filter
    lo = ff["BPFO"] - 2 * ff["fr"]
    hi = ff["BPFI"] + 2 * ff["fr"]
    x_filtered = tb.bandpass(x, fs, lo, hi)  # rule preprocessing

    # Preprocessing: Compute envelope spectrum
    f, S = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule preprocessing

    # Rule R1: Outer Race Fault
    OR_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)  # rule R1

    # Rule R2: Inner Race Fault
    IR_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)  # rule R2

    # Rule R3: Ball Fault
    B_score = tb.sideband_snr(f, S, ff["BSF"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BSF"], bg_hz=4.0)  # rule R3
    B_score_2BSF = tb.sideband_snr(f, S, 2 * ff["BSF"], ff["fr"], n_harm=1, tol_hz=0.02 * 2 * ff["BSF"], bg_hz=4.0)  # rule R3
    B_score = (B_score + B_score_2BSF) / 2  # Average the scores for BSF and 2*BSF

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
