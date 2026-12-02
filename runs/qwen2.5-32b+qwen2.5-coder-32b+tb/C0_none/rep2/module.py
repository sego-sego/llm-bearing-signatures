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
    # Preprocessing
    # rule preprocessing
    bpfo_band = (ff["BPFO"] * 0.98, ff["BPFO"] * 1.02)
    bpfi_band = (ff["BPFI"] * 0.98, ff["BPFI"] * 1.02)
    bsf_band = (ff["BSF"] * 0.98, ff["BSF"] * 1.02)
    
    x_bpfo = tb.bandpass(x, fs, *bpfo_band)
    x_bpfi = tb.bandpass(x, fs, *bpfi_band)
    x_bsf = tb.bandpass(x, fs, *bsf_band)
    
    f_env, S_env = tb.envelope_spectrum(x_bpfo, fs, prewhiten=True)  # rule preprocessing
    f_spec, S_spec = tb.spectrum(x, fs)  # rule preprocessing
    
    # Time-domain statistics
    # rule preprocessing
    kurtosis_bpfo = tb.kurtosis(x_bpfo)
    kurtosis_bpfi = tb.kurtosis(x_bpfi)
    kurtosis_bsf = tb.kurtosis(x_bsf)
    
    # Fault evidence scoring
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2
    IR_score = tb.harmonic_snr(f_spec, S_spec, ff["BPFI"], n_harm=3, tol=0.02) + tb.sideband_snr(f_spec, S_spec, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3
    B_score = tb.harmonic_snr(f_spec, S_spec, ff["BSF"], n_harm=2, tol=0.02) + tb.sideband_snr(f_spec, S_spec, ff["BSF"], ff["FTF"], n_harm=2, tol_hz=1.0, bg_hz=4.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
