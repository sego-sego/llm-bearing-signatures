import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, ifft, fftfreq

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
    
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a
    
    def apply_bandpass(x, lowcut, highcut, fs):
        b, a = butter_bandpass(lowcut, highcut, fs)
        y = filtfilt(b, a, x)
        return y
    
    def envelope_analysis(x):
        analytic_signal = hilbert(x)
        envelope = np.abs(analytic_signal)
        return envelope
    
    def spectral_kurtosis(x, fs):
        n = len(x)
        freqs = fftfreq(n, 1/fs)
        X = fft(x)
        X_abs = np.abs(X)
        X_pow = X_abs ** 2
        X_pow_mean = np.mean(X_pow)
        X_pow_var = np.var(X_pow)
        kurtosis = (np.mean(X_pow ** 2) - X_pow_mean ** 2) / X_pow_var ** 2
        return kurtosis
    
    def score_fault(frequencies, base_freq, mod_freq, envelope_spec):
        scores = []
        for k in range(1, 4):
            freq_idx = np.abs(freqs - k * base_freq).argmin()
            mod_idx = np.abs(freqs - mod_freq).argmin()
            score = envelope_spec[freq_idx] + np.sum(envelope_spec[freq_idx-mod_idx:freq_idx+mod_idx])
            scores.append(score)
        return np.mean(scores)
    
    n = len(x)
    freqs = fftfreq(n, 1/fs)
    envelope = envelope_analysis(apply_bandpass(x, ff["BPFO"] - 0.02 * ff["BPFO"], ff["BPFO"] + 0.02 * ff["BPFO"], fs))
    envelope_spec = np.abs(fft(envelope))
    
    score_OR = score_fault(freqs, ff["BPFO"], ff["fr"], envelope_spec)  # rule R1
    score_IR = score_fault(freqs, ff["BPFI"], ff["fr"], envelope_spec)  # rule R2
    score_B = score_fault(freqs, ff["BSF"], ff["FTF"], envelope_spec)   # rule R3
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
