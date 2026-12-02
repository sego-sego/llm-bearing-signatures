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
    # Since we don't have a direct angular domain resampling, we assume the signal is already in a consistent domain.

    # Bandpass filter signal around hypothesized resonance frequency
    # For each rule, we will bandpass filter around the base frequency
    # Demodulate the filtered signal
    # Calculate the envelope spectrum

    # rule R1
    f, S_env = tb.envelope_spectrum(x, fs, band=(ff["BPFO"] * 0.98, ff["BPFO"] * 1.02), prewhiten=True)
    OR_score = tb.sideband_snr(f, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=0.04 * ff["BPFO"])
    OR_score = max(OR_score, 0)  # Ensure non-negative score

    # rule R2
    f, S_env = tb.envelope_spectrum(x, fs, band=(ff["BPFI"] * 0.98, ff["BPFI"] * 1.02), prewhiten=True)
    IR_score = tb.sideband_snr(f, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=0.04 * ff["BPFI"])
    IR_score = max(IR_score, 0)  # Ensure non-negative score

    # rule R3
    f, S_env = tb.envelope_spectrum(x, fs, band=(ff["BSF"] * 0.98, ff["BSF"] * 1.02), prewhiten=True)
    B_score_bsf = tb.sideband_snr(f, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * ff["BSF"], bg_hz=0.04 * ff["BSF"])
    B_score_bsf = max(B_score_bsf, 0)  # Ensure non-negative score

    # rule R4
    f, S = tb.spectrum(x, fs)
    B_score_ftf = tb.harmonic_snr(f, S, ff["FTF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_score_ftf = max(B_score_ftf, 0)  # Ensure non-negative score

    # Combine scores for ball fault
    B_score = max(B_score_bsf, B_score_ftf)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
