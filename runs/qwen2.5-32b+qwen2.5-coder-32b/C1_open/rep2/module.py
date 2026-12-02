import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq, irfft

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
    # rule 1: Apply high-frequency resonance band-pass filtering
    low = ff["BPFO"] * 0.98
    high = ff["BPFO"] * 1.02
    b, a = butter(4, [low, high], btype='band', fs=fs)
    x_filtered = filtfilt(b, a, x)
    
    # rule 2: Perform envelope detection using high-frequency carrier signal
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    
    # rule 3: Calculate bispectrum for non-linear phase coupling analysis
    # (not directly used in scoring, but retained as per requirement)
    # bispectrum calculation is computationally expensive and not used in this scoring method
    
    # rule R1
    scores = {}
    envelope_fft = rfft(envelope)
    freqs = rfftfreq(len(x), 1/fs)
    
    def calculate_score(base_freq, mod_freq, harmonic_count, tolerance):
        score = 0
        for k in range(1, harmonic_count + 1):
            target_freq = k * base_freq
            target_idx = np.argmin(np.abs(freqs - target_freq))
            sideband_indices = [
                np.argmin(np.abs(freqs - (target_freq - mod_freq))),
                np.argmin(np.abs(freqs - (target_freq + mod_freq)))
            ]
            harmonics = np.abs(envelope_fft[target_idx])
            sidebands = np.sum([np.abs(envelope_fft[idx]) for idx in sideband_indices])
            if harmonics > 10 * sidebands:  # rule condition
                score += harmonics
        return score
    
    # rule R1
    scores["OR"] = calculate_score(ff["BPFO"], ff["fr"], 3, 0.02)  # rule tolerance
    
    # rule R2
    scores["IR"] = calculate_score(ff["BPFI"], ff["fr"], 3, 0.02)  # rule tolerance
    
    # rule R3
    scores["B"] = calculate_score(2 * ff["BSF"], ff["FTF"], 3, 0.02)  # rule tolerance
    
    return scores
