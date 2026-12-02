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
    # Resample signal to a constant angular domain
    # rule preprocessing
    # Bandpass filter signal around hypothesized resonance frequency
    # rule preprocessing
    # Demodulate the filtered signal
    # rule preprocessing
    # Calculate the envelope spectrum
    # rule preprocessing
    # Constraint on the demodulation band
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_freq
    demod_band = (0, demod_band_width)
    
    f_env, S_env = tb.envelope_spectrum(x, fs, band=demod_band, prewhiten=True)
    
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02) + \
               tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02) + \
               tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3
    B_BSF_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02) + \
                  tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R4
    f, S = tb.spectrum(x, fs)
    B_FTF_score = tb.harmonic_snr(f, S, ff["FTF"], n_harm=3, tol=0.02)
    
    B_score = max(B_BSF_score, B_FTF_score)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
