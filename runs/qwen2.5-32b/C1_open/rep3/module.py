import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis
from scipy.fft import fft, ifft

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
    def envelope_analysis(signal, fs):
        analytic_signal = hilbert(signal)
        amplitude_envelope = np.abs(analytic_signal)
        return amplitude_envelope
    
    def band_pass_filter(signal, fs, f_low, f_high):
        nyquist = 0.5 * fs
        low = f_low / nyquist
        high = f_high / nyquist
        b, a = butter(5, [low, high], btype='band')
        y = filtfilt(b, a, signal)
        return y
    
    def spectral_kurtosis(signal, fs):
        N = len(signal)
        f = np.fft.fftfreq(N, 1/fs)[:N//2]
        X = np.fft.fft(signal)[:N//2]
        S = np.abs(X)**2
        kurt = kurtosis(S)
        return kurt
    
    def score_fault(fault, base_freq, harmonics, modulation_freq):
        scores = []
        for k in harmonics:
            freq_bin = int(k * base_freq * N / fs)
            modulated_freq_bin = int(modulation_freq * N / fs)
            for offset in [-1, 1]:
                score = np.abs(fft(signal_envelope)[freq_bin + offset * modulated_freq_bin])
                scores.append(score)
        return np.mean(scores)
    
    N = len(x)
    signal_envelope = envelope_analysis(x, fs)
    kurt = spectral_kurtosis(signal_envelope, fs)
    f_low, f_high = ff["BPFO"] - 0.02 * ff["BPFO"], ff["BPFO"] + 0.02 * ff["BPFO"]
    filtered_signal = band_pass_filter(signal_envelope, fs, f_low, f_high)
    
    OR = score_fault("OR", ff["BPFO"], [1, 2, 3], ff["fr"])  # rule R1
    IR = score_fault("IR", ff["BPFI"], [1, 2, 3], ff["fr"])  # rule R2
    B = score_fault("B", ff["BSF"], [1, 2, 3], ff["FTF"])  # rule R3
    
    return {"OR": OR, "IR": IR, "B": B}
