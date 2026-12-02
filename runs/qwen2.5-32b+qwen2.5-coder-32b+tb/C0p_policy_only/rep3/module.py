import numpy as np
import scipy.signal as spsig
import dsp_toolbox as tb
import math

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
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 0, fs/2)  # Full band-pass filter
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)  # Envelope spectrum with prewhitening
    f_spec, S_spec = tb.spectrum(x, fs)  # Original spectrum
    
    # Scoring based on rules
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)
    OR_sidebands = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFO"])
    OR_score = max(OR_score, OR_sidebands)
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)
    IR_sidebands = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFI"])
    IR_score = max(IR_score, IR_sidebands)
    
    # rule R3
    B_score = tb.harmonic_snr(f_spec, S_spec, ff["BSF"], n_harm=3, tol=0.02)
    B_sidebands = tb.sideband_snr(f_spec, S_spec, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02*ff["BSF"])
    B_score = max(B_score, B_sidebands)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
