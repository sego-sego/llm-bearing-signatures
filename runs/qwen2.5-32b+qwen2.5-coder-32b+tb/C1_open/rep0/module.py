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
    # rule preprocessing step 1
    carrier_freq = fs / 2 - 100  # Choose a carrier frequency near the accelerometer resonance
    modulated_signal = x * np.cos(2 * np.pi * carrier_freq * np.arange(len(x)) / fs)
    
    # rule preprocessing step 2
    lo, hi, sk = tb.kurtogram_band(modulated_signal, fs, max_level=5, min_width=10)
    band_passed_signal = tb.bandpass(modulated_signal, fs, lo, hi, order=4)
    
    # rule preprocessing step 3
    f_env, S_env = tb.envelope_spectrum(band_passed_signal, fs, prewhiten=True)
    
    # Diagnostic rules
    # rule R1
    score_OR = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)
    
    # rule R2
    score_IR = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)
    
    # rule R3
    score_B = tb.sideband_snr(f_env, S_env, 2 * ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * 2 * ff["BSF"], bg_hz=4.0)
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
