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
    # Since we don't have angular data, we assume the signal is already in a consistent domain.
    
    # rule preprocessing
    # Bandpass filter signal around hypothesized resonance frequency
    # Calculate the demodulation band width
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_freq
    
    # rule preprocessing
    # Demodulate the filtered signal
    # rule preprocessing
    # Calculate the envelope spectrum
    # rule preprocessing
    # Constraint on the demodulation band
    _, S_env = tb.envelope_spectrum(x, fs, band=(0, demod_band_width))
    
    # rule R1
    # Fault: OR, Base frequency: BPFO, Domain: envelope_spectrum
    OR_score = tb.harmonic_snr(_, S_env, ff["BPFO"], tol=0.02)
    
    # rule R2
    # Fault: IR, Base frequency: BPFI, Domain: envelope_spectrum
    IR_score = tb.harmonic_snr(_, S_env, ff["BPFI"], tol=0.02)
    
    # rule R3
    # Fault: B, Base frequency: BSF, Domain: envelope_spectrum
    B_BSF_score = tb.sideband_snr(_, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0, bg_hz=4.0)
    
    # rule R4
    # Fault: B, Base frequency: FTF, Domain: spectrum
    f, S = tb.spectrum(x, fs)
    B_FTF_score = tb.harmonic_snr(f, S, ff["FTF"], tol=0.02, n_harm=3)
    
    # Combine scores for ball fault
    B_score = B_BSF_score + B_FTF_score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
