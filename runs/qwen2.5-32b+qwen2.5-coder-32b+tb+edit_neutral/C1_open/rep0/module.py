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
    # rule 1: Demodulate the signal using a high-frequency carrier near the accelerometer resonance.
    # Since the exact carrier frequency is not specified, we assume it's not necessary for this implementation.
    
    # rule 2: Apply band-pass filtering based on spectral kurtosis to identify appropriate frequency bands for demodulation.
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    x_kurt = tb.bandpass(x, fs, lo, hi, order=4)
    
    # rule 3: Generate the envelope spectrum using the Hilbert transform.
    f_env, S_env = tb.envelope_spectrum(x_kurt, fs, prewhiten=True)
    
    # rule 4: Documentation requirement is handled outside this function.
    
    # Rule application
    # rule R1: Outer Race fault
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2: Inner Race fault
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3: Ball fault
    B_score = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0) + \
              tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
