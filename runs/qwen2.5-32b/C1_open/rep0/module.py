import numpy as np
from scipy.signal import hilbert, butter, filtfilt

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
    def envelope_spectrum(signal, fs):
        analytic_signal = hilbert(signal)
        amplitude_envelope = np.abs(analytic_signal)
        return amplitude_envelope
    
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        if low >= high:
            low, high = high, low
        b, a = butter(order, [low, high], btype='band')
        return b, a
    
    def bandpass_filter(data, lowcut, highcut, fs, order=5):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        y = filtfilt(b, a, data)
        return y
    
    def compute_score(freqs, envelope, fs):
        score = 0.0
        for freq in freqs:
            idx = int(freq / (fs / len(envelope)))
            if idx < len(envelope):
                score += envelope[idx]
        return score
    
    # rule preprocessing
    # Apply band-pass filtering based on spectral kurtosis to identify appropriate frequency bands for demodulation.
    lowcut = ff["BPFI"] - 0.05 * ff["BPFI"]
    highcut = ff["BPFO"] + 0.05 * ff["BPFO"]
    filtered_signal = bandpass_filter(x, lowcut, highcut, fs)
    envelope = envelope_spectrum(filtered_signal, fs)
    
    # rule R1
    bpfo_harmonics = [ff["BPFO"] * k for k in range(1, 4)]
    sidebands = [ff["BPFO"] + k * ff["fr"] for k in [-1, 1]] + [ff["BPFO"] * k + k * ff["fr"] for k in range(2, 4)]
    or_score = compute_score(bpfo_harmonics + sidebands, envelope, fs) # rule R1
    
    # rule R2
    bpfi_harmonics = [ff["BPFI"] * k for k in range(1, 4)]
    sidebands = [ff["BPFI"] + k * ff["fr"] for k in [-1, 1]] + [ff["BPFI"] * k + k * ff["fr"] for k in range(2, 4)]
    ir_score = compute_score(bpfi_harmonics + sidebands, envelope, fs) # rule R2
    
    # rule R3
    bsf_harmonics = [2 * ff["BSF"] * k for k in range(1, 4)]
    sidebands = [2 * ff["BSF"] + k * ff["FTF"] for k in [-1, 1]] + [2 * ff["BSF"] * k + k * ff["FTF"] for k in range(2, 4)]
    b_score = compute_score(bsf_harmonics + sidebands, envelope, fs) # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
