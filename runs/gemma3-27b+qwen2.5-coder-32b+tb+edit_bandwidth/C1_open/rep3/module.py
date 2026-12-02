import numpy as np
import scipy.signal as ss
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
    # Resample signal to a constant angular domain (not implemented, assume signal is already in constant angular domain)
    # Bandpass filter signal around hypothesized resonance frequency
    # rule preprocessing
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    band_width = 3 * max_freq
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=band_width)  # Correctly unpacking the three values
    x_filtered = tb.bandpass(x, fs, lo, hi)

    # Demodulate the filtered signal
    # rule preprocessing
    env = tb.envelope(x_filtered, fs, band=(lo, hi))

    # Calculate the envelope spectrum
    # rule preprocessing
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, band=(lo, hi), prewhiten=True)

    # Spectrum for FTF rule
    # rule preprocessing
    f, S = tb.spectrum(x, fs)

    # Rule R1: OR fault
    # rule R1
    OR_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)
    OR_score = max(0, OR_snr - np.log(3))

    # Rule R2: IR fault
    # rule R2
    IR_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)
    IR_score = max(0, IR_snr - np.log(3))

    # Rule R3: Ball fault (BSF)
    # rule R3
    B_snr_BSF = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)
    B_score_BSF = max(0, B_snr_BSF - np.log(3))

    # Rule R4: Ball fault (FTF)
    # rule R4
    B_snr_FTF = tb.harmonic_snr(f, S, ff["FTF"], tol=0.02)
    B_score_FTF = max(0, B_snr_FTF - np.log(2))

    # Combine scores for ball fault
    B_score = B_score_BSF + B_score_FTF

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
