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
    # Apply high-frequency resonance band-pass filtering
    x_bp = tb.bandpass(x, fs, 0.1 * fs, 0.5 * fs)  # rule preprocessing step 1
    
    # Perform envelope detection using high-frequency carrier signal
    env = tb.envelope(x_bp, fs)  # rule preprocessing step 2
    
    # Calculate envelope spectrum
    f_env, S_env = tb.envelope_spectrum(env, fs)
    
    # rule R1
    # Calculate sideband SNR for BPFO
    or_score = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)  # rule R1
    
    # rule R2
    # Calculate sideband SNR for BPFI
    ir_score = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)  # rule R2
    
    # rule R3
    # Calculate sideband SNR for 2*BSF
    b_score = tb.sideband_snr(f_env, S_env, 2 * ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * 2 * ff["BSF"], bg_hz=8.0)  # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
