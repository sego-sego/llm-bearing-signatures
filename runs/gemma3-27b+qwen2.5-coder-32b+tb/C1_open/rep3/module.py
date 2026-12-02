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
    x_resampled = tb.bandpass(x, fs, 0, fs/2)  # Resample signal to a constant angular domain
    
    # rule R1
    f_or, S_or = tb.envelope_spectrum(x_resampled, fs, band=(ff["BPFO"]*0.98, ff["BPFO"]*1.02), prewhiten=True)
    snr_or = tb.sideband_snr(f_or, S_or, ff["BPFO"], ff["fr"], tol_hz=fs/len(x))
    score_or = snr_or if not np.isnan(snr_or) else 0.0
    
    # rule R2
    f_ir, S_ir = tb.envelope_spectrum(x_resampled, fs, band=(ff["BPFI"]*0.98, ff["BPFI"]*1.02), prewhiten=True)
    snr_ir = tb.sideband_snr(f_ir, S_ir, ff["BPFI"], ff["fr"], tol_hz=fs/len(x))
    score_ir = snr_ir if not np.isnan(snr_ir) else 0.0
    
    # rule R3
    f_b, S_b = tb.envelope_spectrum(x_resampled, fs, band=(ff["BSF"]*0.98, ff["BSF"]*1.02), prewhiten=True)
    snr_b = tb.sideband_snr(f_b, S_b, ff["BSF"], ff["FTF"], tol_hz=fs/len(x))
    score_b1 = snr_b if not np.isnan(snr_b) else 0.0
    
    # rule R4
    f_ftf, S_ftf = tb.spectrum(x_resampled, fs)
    snr_ftf = tb.harmonic_snr(f_ftf, S_ftf, ff["FTF"], tol=0.02)
    score_b2 = snr_ftf if not np.isnan(snr_ftf) else 0.0
    
    # Combine scores for ball faults
    score_b = max(score_b1, score_b2)
    
    return {"OR": score_or, "IR": score_ir, "B": score_b}
