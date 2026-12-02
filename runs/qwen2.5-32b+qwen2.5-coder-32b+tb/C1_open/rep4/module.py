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
    # rule 1: Apply band-pass filter around bearing characteristic frequencies
    lo = min(ff.values())
    hi = max(ff.values()) * 2
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)
    
    # rule 2: Perform envelope analysis
    # rule 3: Compute spectral kurtosis
    lo_kurt, hi_kurt, sk = tb.kurtogram_band(x_filtered, fs, max_level=5, min_width=1.0)
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, band=(lo_kurt, hi_kurt), prewhiten=True)
    
    # rule R1
    # rule base_frequency: BPFO
    # rule evidence: Harmonics of BPFO (k*BPFO, k=1..3)
    # rule modulation: Sidebands spaced by fr
    # rule condition: Amplitude at BPFO and harmonics significantly higher than healthy baseline
    # rule tolerance: +-2% slip
    score_OR = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)
    
    # rule R2
    # rule base_frequency: BPFI
    # rule evidence: Harmonics of BPFI (k*BPFI, k=1..3)
    # rule modulation: Sidebands spaced by fr
    # rule condition: Amplitude at BPFI and harmonics significantly higher than healthy baseline
    # rule tolerance: +-2% slip
    score_IR = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)
    
    # rule R3
    # rule base_frequency: BSF
    # rule evidence: BSF and 2*BSF
    # rule modulation: Sidebands spaced by FTF
    # rule condition: Amplitude at BSF and 2*BSF significantly higher than healthy baseline
    # rule tolerance: +-2% slip
    score_B = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=2, tol_hz=0.02 * ff["BSF"], bg_hz=8.0)
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
