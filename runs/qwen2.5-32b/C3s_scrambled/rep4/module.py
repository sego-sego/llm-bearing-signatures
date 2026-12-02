import numpy as np
from scipy.signal import hilbert, periodogram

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
    # Compute envelope spectrum
    analytic_signal = hilbert(x)
    amplitude_envelope = np.abs(analytic_signal)
    f, Pxx = periodogram(amplitude_envelope, fs=fs)
    
    # Compute frequency spectrum
    _, Pxx_signal = periodogram(x, fs=fs)

    # rule R1: Outer Race (OR) fault detection
    or_score = 0
    for k in range(1, 4):
        bpfo_bin = np.round(ff["BPFO"] / fs * len(x)).astype(int)
        or_score += np.sum(Pxx[(bpfo_bin - 2):(bpfo_bin + 2)])
        for m in range(1, 3):
            sideband_bin = np.round((ff["BPFO"] + m * ff["fr"]) / fs * len(x)).astype(int)
            or_score += np.sum(Pxx[(sideband_bin - 2):(sideband_bin + 2)])
            sideband_bin = np.round((ff["BPFO"] - m * ff["fr"]) / fs * len(x)).astype(int)
            or_score += np.sum(Pxx[(sideband_bin - 2):(sideband_bin + 2)])
    
    # rule R2: Inner Race (IR) fault detection
    ir_score = 0
    for k in range(1, 4):
        bpfi_bin = np.round(ff["BPFI"] / fs * len(x)).astype(int)
        ir_score += np.sum(Pxx[(bpfi_bin - 2):(bpfi_bin + 2)])
        for m in range(1, 3):
            sideband_bin = np.round((ff["BPFI"] + m * ff["fr"]) / fs * len(x)).astype(int)
            ir_score += np.sum(Pxx[(sideband_bin - 2):(sideband_bin + 2)])
            sideband_bin = np.round((ff["BPFI"] - m * ff["fr"]) / fs * len(x)).astype(int)
            ir_score += np.sum(Pxx[(sideband_bin - 2):(sideband_bin + 2)])
    
    # rule R3: Ball (B) fault detection
    b_score = 0
    for k in range(1, 4):
        bsf_bin = np.round(ff["BSF"] / fs * len(x)).astype(int)
        b_score += np.sum(Pxx[(bsf_bin - 2):(bsf_bin + 2)])
        for m in range(1, 3):
            sideband_bin = np.round((ff["BSF"] + m * ff["fr"]) / fs * len(x)).astype(int)
            b_score += np.sum(Pxx[(sideband_bin - 2):(sideband_bin + 2)])
            sideband_bin = np.round((ff["BSF"] - m * ff["fr"]) / fs * len(x)).astype(int)
            b_score += np.sum(Pxx[(sideband_bin - 2):(sideband_bin + 2)])
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
