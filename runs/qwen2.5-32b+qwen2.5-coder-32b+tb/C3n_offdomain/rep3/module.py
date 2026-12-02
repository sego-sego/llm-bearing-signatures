import numpy as np
import scipy.signal as sig
import scipy.fft as fft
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
    
    # Preprocessing: Compute the envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule preprocessing

    # Preprocessing: Compute the cepstrum
    quef, cepstrum_values = tb.cepstrum(x)  # rule preprocessing

    # Rule R1: OR fault
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R1

    # Rule R2: IR fault
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R2

    # Rule R3: B fault
    B_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0) + \
              tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
