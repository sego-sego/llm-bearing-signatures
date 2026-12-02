import numpy as np
import scipy.signal as ss
import scipy.fft as sf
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
    # Resample signal to a constant angular domain (not applicable here, assuming uniform sampling)
    # Bandpass filter signal around hypothesized resonance frequency
    max_harmonic_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_bandwidth = 3 * max_harmonic_freq
    x_filtered = tb.bandpass(x, fs, 0, demod_bandwidth)
    
    # Demodulate the filtered signal
    # Calculate the envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)
    # rule R3
    B_BSF_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)
    # rule R4
    f, S = tb.spectrum(x_filtered, fs)
    B_FTF_score = tb.harmonic_snr(f, S, ff["FTF"], tol=0.02)
    
    B_score = B_BSF_score + B_FTF_score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
