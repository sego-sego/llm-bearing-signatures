import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # Preprocessing: Apply band-pass filter around bearing characteristic frequencies
    # rule preprocessing
    f1 = min(ff.values()) - fs / len(x)
    f2 = max(ff.values()) + fs / len(x)
    sos = scipy.signal.butter(4, [f1, f2], btype='band', fs=fs, output='sos')
    x_filtered = scipy.signal.sosfilt(sos, x)
    
    # Preprocessing: Perform envelope analysis
    # rule preprocessing
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    
    # Preprocessing: Compute spectral kurtosis
    # rule preprocessing
    f, Pxx = scipy.signal.welch(envelope, fs, nperseg=256, noverlap=128)
    kurtosis = scipy.stats.kurtosis(Pxx)
    kurtosis_threshold = np.mean(kurtosis) + np.std(kurtosis)
    freq_mask = kurtosis > kurtosis_threshold
    f_kurtosis = f[freq_mask]
    Pxx_kurtosis = Pxx[freq_mask]
    
    def compute_score(base_freq, harmonics, modulation_freq, tolerance):
        score = 0.0
        base_bin = int(round(base_freq / fs * len(x)))
        tolerance_bins = int(round(tolerance * base_bin))
        for k in harmonics:
            freq = k * base_freq
            freq_bin = int(round(freq / fs * len(x)))
            for sideband in [-modulation_freq, 0, modulation_freq]:
                sideband_bin = int(round(sideband / fs * len(x)))
                target_bin = freq_bin + sideband_bin
                if 0 <= target_bin < len(x) // 2:
                    freq_diff = np.abs(f_kurtosis - freq)
                    if freq_diff.size > 0:
                        min_diff_index = freq_diff.argmin()
                        score += Pxx_kurtosis[min_diff_index]
        return score
    
    # Rule R1: Outer race fault
    # rule R1
    OR_score = compute_score(ff["BPFO"], [1, 2, 3], ff["fr"], 0.02)
    
    # Rule R2: Inner race fault
    # rule R2
    IR_score = compute_score(ff["BPFI"], [1, 2, 3], ff["fr"], 0.02)
    
    # Rule R3: Ball fault
    # rule R3
    B_score = compute_score(ff["BSF"], [1, 2], ff["FTF"], 0.02)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
