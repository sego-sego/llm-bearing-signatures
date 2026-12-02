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
        return np.fft.fft(amplitude_envelope)[:len(signal)//2], np.fft.fftfreq(len(signal), 1/fs)[:len(signal)//2]
    
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a
    
    def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        y = filtfilt(b, a, data)
        return y
    
    # rule R1, R2, R3: Filter signal to remove noise and irrelevant frequencies
    lowcut = 0.1 * min(ff.values())
    highcut = 1.5 * max(ff.values())
    filtered_signal = butter_bandpass_filter(x, lowcut, highcut, fs)
    
    # rule R1, R2, R3: Compute the envelope spectrum
    env_spectrum, freqs = envelope_spectrum(filtered_signal, fs)
    
    def score_harmonics(base_freq, harmonics, freqs, spectrum, tolerance=0.02):
        scores = []
        for k in range(1, harmonics+1):
            target_freq = k * base_freq
            idx = (np.abs(freqs - target_freq)).argmin()
            lower_idx = (np.abs(freqs - target_freq * (1 - tolerance))).argmin()
            upper_idx = (np.abs(freqs - target_freq * (1 + tolerance))).argmin()
            sidebands = np.sum(np.abs(spectrum[lower_idx:upper_idx]))
            scores.append(np.abs(spectrum[idx]) / (np.mean(np.abs(spectrum)) + 1e-10))
            scores[-1] += sidebands / (np.mean(np.abs(spectrum)) + 1e-10)
        return np.mean(scores)
    
    # rule R1: Score for Outer Race fault
    OR_score = score_harmonics(ff["BPFO"], 3, freqs, env_spectrum)
    
    # rule R2: Score for Inner Race fault
    IR_score = score_harmonics(ff["BPFI"], 3, freqs, env_spectrum)
    
    # rule R3: Score for Ball fault
    B_score = score_harmonics(ff["BSF"], 3, freqs, env_spectrum)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
