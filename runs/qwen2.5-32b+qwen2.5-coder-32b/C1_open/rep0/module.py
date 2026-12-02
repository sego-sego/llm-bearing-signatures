import numpy as np
from scipy.signal import hilbert, butter, filtfilt
from scipy.fft import fft, ifft, fftshift, ifftshift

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
    
    # rule preprocessing: Band-pass filtering based on spectral kurtosis
    def spectral_kurtosis(x, fs):
        f, Pxx = compute_psd(x, fs)
        k = np.zeros_like(Pxx)
        for i in range(1, len(k) - 1):
            k[i] = (len(x) * Pxx[i] ** 2) / (np.sum(Pxx) ** 2 - len(x) * np.sum(Pxx ** 2))
        return f, k
    
    def compute_psd(x, fs):
        n = len(x)
        X = fft(x)
        Pxx = (1 / n) * (X * np.conj(X))
        f = np.fft.fftfreq(n, d=1/fs)
        return f, Pxx
    
    def bandpass_filter(x, low, high, fs, order=4):
        if low < 0 or high < 0 or low >= high:
            return x  # Return original signal if invalid band
        nyquist = 0.5 * fs
        low = low / nyquist
        high = high / nyquist
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, x)
    
    f, k = spectral_kurtosis(x, fs)
    k_peak_idx = np.argmax(k)
    low, high = f[k_peak_idx] - 100, f[k_peak_idx] + 100
    x_filtered = bandpass_filter(x, low, high, fs)
    
    # rule preprocessing: Demodulate the signal using a high-frequency carrier near the accelerometer resonance
    carrier_freq = np.mean([ff["BPFO"], ff["BPFI"], ff["BSF"]])
    carrier = np.cos(2 * np.pi * carrier_freq * np.arange(len(x)) / fs)
    x_demodulated = x_filtered * carrier
    
    # rule preprocessing: Generate the envelope spectrum using the Hilbert transform
    analytic_signal = hilbert(x_demodulated)
    envelope = np.abs(analytic_signal)
    f, Pxx_env = compute_psd(envelope, fs)
    
    # rule R1: Harmonics k*BPFO, k=1..3 with sidebands spaced by fr
    def calculate_score(f, Pxx, base_freq, modulation_freq, harmonics=[1, 2, 3], tolerance=0.02):
        score = 0
        for k in harmonics:
            freq_k = k * base_freq
            idx = np.argmin(np.abs(f - freq_k))
            tolerance_idx = int(tolerance * len(f) / fs)
            score += np.max(Pxx[max(0, idx - tolerance_idx):min(len(f), idx + tolerance_idx + 1)])
            for sideband in [-1, 1]:
                sideband_freq = freq_k + sideband * modulation_freq
                sideband_idx = np.argmin(np.abs(f - sideband_freq))
                score += np.max(Pxx[max(0, sideband_idx - tolerance_idx):min(len(f), sideband_idx + tolerance_idx + 1)])
        return score
    
    score_OR = calculate_score(f, Pxx_env, ff["BPFO"], ff["fr"])  # rule R1
    
    # rule R2: Harmonics k*BPFI, k=1..3 with sidebands spaced by fr
    score_IR = calculate_score(f, Pxx_env, ff["BPFI"], ff["fr"])  # rule R2
    
    # rule R3: Harmonics k*2BSF, k=1..3 with sidebands spaced by FTF
    score_B = calculate_score(f, Pxx_env, 2 * ff["BSF"], ff["FTF"])  # rule R3
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
