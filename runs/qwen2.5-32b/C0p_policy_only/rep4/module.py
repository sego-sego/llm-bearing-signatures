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
    n = len(x)
    freqs, psd = periodogram(x, fs=fs)
    
    # Compute the envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    _, env_spec = periodogram(envelope, fs=fs)
    
    def get_frequency_bin(f, freqs):
        bin_idx = np.argmin(np.abs(freqs - f))
        return bin_idx
    
    def score_fault(base_freq, harmonics, domain, tolerance=0.02):
        scores = []
        for k in range(1, harmonics + 1):
            target_freq = k * base_freq
            bin_idx = get_frequency_bin(target_freq, freqs)
            bin_range = int(tolerance * len(freqs) / 2)
            bin_range = max(1, bin_range)  # Ensure at least one bin
            window = domain[bin_idx - bin_range: bin_idx + bin_range + 1]
            score = np.mean(window)
            scores.append(score)
        return np.mean(scores)
    
    # rule R1
    score_OR = score_fault(ff["BPFO"], 3, env_spec)
    
    # rule R2
    score_IR = score_fault(ff["BPFI"], 3, env_spec)
    
    # rule R3
    score_B = score_fault(ff["BSF"], 3, psd)
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
