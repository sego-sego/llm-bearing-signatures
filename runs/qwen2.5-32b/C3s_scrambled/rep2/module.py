import numpy as np
from scipy.signal import hilbert, welch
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
    # Compute the envelope spectrum of the signal
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    f, Pxx = welch(envelope, fs=fs, nperseg=len(x))
    
    # Compute the time-domain statistics (kurtosis, crest factor)
    kurt = kurtosis(x)
    crest_factor = np.max(np.abs(x)) / np.sqrt(np.mean(x**2))
    
    # Define a helper function to calculate the score for a given base frequency and harmonics
    def calculate_score(base_freq, harmonics, tolerance=0.02):
        scores = []
        for k in harmonics:
            target_freq = k * base_freq
            bin_idx = np.round(target_freq / (fs / len(x))).astype(int)
            # Apply tolerance
            lower_bin = np.round((target_freq * (1 - tolerance)) / (fs / len(x))).astype(int)
            upper_bin = np.round((target_freq * (1 + tolerance)) / (fs / len(x))).astype(int)
            freq_range = Pxx[lower_bin:upper_bin+1]
            if len(freq_range) > 0:
                score = np.mean(freq_range)
            else:
                score = 0
            scores.append(score)
        return np.mean(scores)
    
    # rule R1
    OR_score = calculate_score(ff["BPFO"], [1, 2, 3])
    
    # rule R2
    IR_score = calculate_score(ff["BPFI"], [1, 2, 3])
    
    # rule R3
    B_score1 = calculate_score(ff["BSF"], [1, 2, 3])
    
    # rule R4
    B_score2 = calculate_score(2 * ff["BSF"], [1])
    
    # Combine ball fault scores
    B_score = max(B_score1, B_score2)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
