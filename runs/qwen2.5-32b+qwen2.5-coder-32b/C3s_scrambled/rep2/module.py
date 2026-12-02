import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis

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
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    f, Pxx = compute_psd(envelope, fs)
    
    kurt_val = kurtosis(x)
    crest_factor = np.max(np.abs(x)) / np.mean(np.abs(x))
    
    # rule R1
    OR_score = harmonic_score(Pxx, f, ff["BPFO"], fs, ff["fr"])
    
    # rule R2
    IR_score = harmonic_score(Pxx, f, ff["BPFI"], fs, ff["fr"])
    
    # rule R3
    B_score = harmonic_score(Pxx, f, ff["BSF"], fs, ff["fr"])
    
    # rule R4
    B_score += harmonic_score(Pxx, f, 2*ff["BSF"], fs, ff["fr"])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

def compute_psd(x, fs):
    n = len(x)
    Pxx = np.abs(np.fft.fft(x))**2 / n
    f = np.fft.fftfreq(n, 1/fs)
    return f[:n//2], Pxx[:n//2]

def harmonic_score(Pxx, f, base_freq, fs, mod_freq):
    tolerance = 0.02 * base_freq  # rule tolerance
    score = 0.0
    for k in range(1, 4):  # rule evidence
        freq_k = k * base_freq
        f_indices = np.where((f >= freq_k - tolerance) & (f <= freq_k + tolerance))[0]
        if f_indices.size > 0:
            score += np.sum(Pxx[f_indices])
        for m in range(1, 5):  # rule modulation
            mod_freq_k = freq_k + m * mod_freq
            f_indices_mod = np.where((f >= mod_freq_k - tolerance) & (f <= mod_freq_k + tolerance))[0]
            if f_indices_mod.size > 0:
                score += np.sum(Pxx[f_indices_mod])
            mod_freq_k = freq_k - m * mod_freq
            f_indices_mod = np.where((f >= mod_freq_k - tolerance) & (f <= mod_freq_k + tolerance))[0]
            if f_indices_mod.size > 0:
                score += np.sum(Pxx[f_indices_mod])
    return score
