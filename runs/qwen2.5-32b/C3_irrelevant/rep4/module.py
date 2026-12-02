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
    analytic_signal = hilbert(x)  # rule preprocessing
    envelope = np.abs(analytic_signal)
    f, Pxx = periodogram(envelope, fs)  # rule preprocessing

    # Compute time-domain statistics
    mad = np.median(np.abs(x - np.median(x)))  # rule preprocessing

    # Compute spectral lines and harmonics
    def score_fault(base_freq, domain="spectrum"):
        scores = []
        for k in range(1, 4):  # rule R1, R2, R3
            freq = k * base_freq
            idx = np.round(freq * len(x) / fs).astype(int)
            idx_range = np.arange(max(0, idx - 2), min(len(f), idx + 2))  # rule R1, R2, R3
            score = np.mean(Pxx[idx_range]) if domain == "spectrum" else np.mean(envelope[idx_range])  # rule R1, R2, R3
            scores.append(score)
        return np.mean(scores)

    # Score for OR fault
    OR_score = score_fault(ff["BPFO"], "envelope_spectrum")  # rule R1
    OR_score /= (mad + 1e-10)  # guard against division by zero

    # Score for IR fault
    IR_score = score_fault(ff["BPFI"], "envelope_spectrum")  # rule R2
    IR_score /= (mad + 1e-10)  # guard against division by zero

    # Score for B fault
    B_score = score_fault(ff["BSF"], "spectrum")  # rule R3
    B_score /= (mad + 1e-10)  # guard against division by zero

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
