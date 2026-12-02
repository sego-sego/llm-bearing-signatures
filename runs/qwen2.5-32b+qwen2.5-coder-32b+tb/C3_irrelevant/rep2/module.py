import numpy as np
import scipy.signal
import scipy.fft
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
    f, envelope_spec = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # rule R1
    OR_score = tb.sideband_snr(f, envelope_spec, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFO"], bg_hz=4.0)
    OR_score = max(0, OR_score)  # Ensure score is non-negative
    
    # rule R2
    IR_score = tb.sideband_snr(f, envelope_spec, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFI"], bg_hz=4.0)
    IR_score = max(0, IR_score)  # Ensure score is non-negative
    
    # rule R3
    BSF_score = tb.sideband_snr(f, envelope_spec, ff["BSF"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BSF"], bg_hz=4.0)
    BSF_snr, _ = tb.line_snr(f, envelope_spec, 2*ff["BSF"], tol=0.02, bg_hz=8.0)
    BSF_score += BSF_snr
    BSF_score = max(0, BSF_score)  # Ensure score is non-negative
    
    return {"OR": OR_score, "IR": IR_score, "B": BSF_score}
