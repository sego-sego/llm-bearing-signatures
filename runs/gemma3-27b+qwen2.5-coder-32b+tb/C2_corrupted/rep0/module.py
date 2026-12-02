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
    x = tb.bandpass(x, fs, ff["fr"] - 0.5, ff["fr"] + 0.5)  # Resample to constant angular increments
    x = tb.highpass(x, fs, 1.0)  # Demodulate high-frequency resonance
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)  # Compute envelope spectrum

    # Fault Evidence Scores
    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # rule R1
    snr_OR = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=5, tol=0.02)
    scores["OR"] = snr_OR if snr_OR > 3 else 0.0

    # rule R2
    snr_IR = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=5, tol=0.02)
    scores["IR"] = snr_IR if snr_IR > 3 else 0.0

    # rule R3
    snr_B = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=4, tol=0.02)
    scores["B"] = snr_B if snr_B > 2.5 else 0.0

    # rule R4
    f_spec, S_spec = tb.spectrum(x, fs)
    sideband_snr_OR = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFO"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    scores["OR"] += sideband_snr_OR if sideband_snr_OR > 2 else 0.0

    return scores
