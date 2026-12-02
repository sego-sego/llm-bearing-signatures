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
    
    # Preprocessing
    # rule preprocessing
    # Apply band-pass filtering based on spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=3 * max(3 * ff["BPFO"], 3 * ff["BPFI"], 6 * ff["BSF"]) + ff["fr"])
    x_bp = tb.bandpass(x, fs, lo, hi)
    
    # Demodulate the signal using a high-frequency carrier near the accelerometer resonance
    # Not explicitly implemented as the kurtogram band should capture the necessary signal
    
    # Generate the envelope spectrum using the Hilbert transform
    f_env, S_env = tb.envelope_spectrum(x_bp, fs, band=(lo, hi), prewhiten=True)
    
    # Score calculation
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02*ff["BPFO"])
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02*ff["BPFI"])
    
    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["FTF"], tol_hz=0.02*2*ff["BSF"])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
