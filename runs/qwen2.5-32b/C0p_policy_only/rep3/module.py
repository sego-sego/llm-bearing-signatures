import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft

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
    
    # Preprocessing steps
    # Band-pass filter the signal
    low_freq = min(ff["BPFI"], ff["BPFO"])
    high_freq = max(ff["BPFI"], ff["BPFO"])
    b, a = butter(4, [low_freq / (fs / 2), high_freq / (fs / 2)], btype='band')
    x_filtered = filtfilt(b, a, x)  # rule preprocessing
    
    # Compute the envelope spectrum
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))  # rule preprocessing
    
    # Compute the spectrum of the original signal
    spectrum = np.abs(fft(x_filtered))  # rule preprocessing
    
    # Define helper function to calculate scores
    def calc_score(spectrum, fs, base_freq, harmonics, modulation_freq, tolerance):
        scores = []
        for k in range(1, harmonics + 1):
            bin_idx = int((k * base_freq) / (fs / len(x)))
            bin_idx_min = int((k * base_freq * (1 - tolerance)) / (fs / len(x)))
            bin_idx_max = int((k * base_freq * (1 + tolerance)) / (fs / len(x)))
            scores.append(np.mean(spectrum[bin_idx_min:bin_idx_max]))
        sideband_idx1 = int((base_freq + modulation_freq) / (fs / len(x)))
        sideband_idx2 = int((base_freq - modulation_freq) / (fs / len(x)))
        scores.append(np.mean(spectrum[sideband_idx1 - 1:sideband_idx1 + 1]))
        scores.append(np.mean(spectrum[sideband_idx2 - 1:sideband_idx2 + 1]))
        return np.sum(scores)
    
    # Calculate scores for each fault
    OR_score = calc_score(envelope_spectrum, fs, ff["BPFO"], 3, ff["fr"], 0.02)  # rule R1
    IR_score = calc_score(envelope_spectrum, fs, ff["BPFI"], 3, ff["fr"], 0.02)  # rule R2
    B_score = calc_score(spectrum, fs, ff["BSF"], 3, ff["FTF"], 0.02)  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
