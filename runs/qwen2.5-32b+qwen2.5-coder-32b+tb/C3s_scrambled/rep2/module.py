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
    
    # Preprocessing
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule preprocessing
    
    kurtosis_x = tb.kurtosis(x)  # rule preprocessing
    crest_factor_x = tb.crest_factor(x)  # rule preprocessing
    
    # Rule R1: OR fault
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)  # rule R1
    OR_score += tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R1
    
    # Rule R2: IR fault
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)  # rule R2
    IR_score += tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R2
    
    # Rule R3: B fault (BSF)
    B_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)  # rule R3
    B_score += tb.sideband_snr(f_env, S_env, ff["BSF"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R3
    
    # Rule R4: B fault (2*BSF)
    B_score_line, _ = tb.line_snr(f_env, S_env, 2 * ff["BSF"], tol=0.02, bg_hz=8.0)  # rule R4
    B_score += B_score_line
    B_score_sidebands = tb.sideband_snr(f_env, S_env, 2 * ff["BSF"], ff["fr"], tol_hz=1.0, bg_hz=4.0)  # rule R4
    B_score += B_score_sidebands
    
    # Ensure finite scores
    OR_score = np.nan_to_num(OR_score, nan=0.0, posinf=1e6, neginf=-1e6)
    IR_score = np.nan_to_num(IR_score, nan=0.0, posinf=1e6, neginf=-1e6)
    B_score = np.nan_to_num(B_score, nan=0.0, posinf=1e6, neginf=-1e6)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
