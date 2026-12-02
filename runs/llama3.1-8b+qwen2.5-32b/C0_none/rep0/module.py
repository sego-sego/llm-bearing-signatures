import numpy as np
from scipy.signal import welch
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
    n = len(x)
    freqs, psd = welch(x, fs, nperseg=n)
    
    def find_peak(freq, tolerance=0.05):
        idx = (np.abs(freqs - freq)).argmin()
        idx_range = int(tolerance * n / fs)
        start_idx = max(0, idx - idx_range)
        end_idx = min(len(psd), idx + idx_range)
        if start_idx < end_idx:
            return np.max(psd[start_idx:end_idx])
        return 0
    
    def cepstrum(x):
        fft = np.fft.fft(x)
        magnitude = np.abs(fft)
        log_magnitude = np.log(magnitude)
        cepstrum = np.fft.ifft(log_magnitude)
        return np.abs(cepstrum)
    
    def find_cepstrum_peak(freq, tolerance=0.05):
        cep_freqs = 1 / freqs[1:]
        idx = (np.abs(cep_freqs - freq)).argmin()
        idx_range = int(tolerance * n / fs)
        cepstrum = cepstrum(x)
        start_idx = max(0, idx - idx_range)
        end_idx = min(len(cepstrum), idx + idx_range)
        if start_idx < end_idx:
            return np.max(cepstrum[start_idx:end_idx])
        return 0
    
    def kurtosis_score(x):
        return kurtosis(x, fisher=False)
    
    OR = 0
    IR = 0
    B = 0
    
    # rule R1
    if ff["BPFO"] > 0:
        freq = ff["BPFO"]
        OR += find_peak(freq)
        OR += find_peak(freq + ff["fr"])
    
    # rule R2
    if ff["BPFI"] > 0:
        freq = ff["BPFI"]
        IR += find_peak(freq)
        IR += find_peak(freq + ff["fr"])
    
    # rule R3
    if ff["BSF"] > 0:
        freq = ff["BSF"]
        B += np.mean(psd[np.abs(freqs - freq) < 0.1 * freq])
        B += np.mean(psd[np.abs(freqs - 2 * freq) < 0.1 * freq])
        B += np.mean(psd[np.abs(freqs - 3 * freq) < 0.1 * freq])
    
    # rule R4
    if ff["BSF"] > 0:
        freq = ff["BSF"]
        B += find_cepstrum_peak(freq)
        B += find_cepstrum_peak(2 * freq)
        B += find_cepstrum_peak(3 * freq)
    
    # rule R5
    B += kurtosis_score(x)
    
    # rule R6
    if ff["FTF"] > 0:
        freq = ff["FTF"]
        OR += find_peak(freq)
    
    # rule R7
    if ff["FTF"] > 0:
        freq = ff["FTF"]
        IR += find_peak(freq)
    
    # rule R8
    if ff["BSF"] > 0:
        freq = 2 * ff["BSF"]
        B += find_peak(freq)
    
    return {"OR": OR, "IR": IR, "B": B}
