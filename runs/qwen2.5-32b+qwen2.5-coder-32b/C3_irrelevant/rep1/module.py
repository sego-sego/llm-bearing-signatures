import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # rule preprocessing
    N = len(x)
    freq_res = fs / N
    X = scipy.fft.fft(x)
    X_mag = np.abs(X[:N//2])
    freqs = np.fft.fftfreq(N, 1/fs)[:N//2]
    
    # rule envelope_spectrum
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    env_fft = scipy.fft.fft(envelope)
    env_mag = np.abs(env_fft[:N//2])
    
    # rule kurtosis
    kurtosis = scipy.stats.kurtosis(x)
    
    # rule R1
    def score_fault(base_freq, harmonics, tolerance, spectrum):
        base_bin = int(round(base_freq / freq_res))
        tolerance_bins = int(round(tolerance * base_bin))
        score = 0
        for k in harmonics:
            target_bin = int(round(k * base_freq / freq_res))
            for mod in [-1, 0, 1]:  # sidebands spaced by fr
                mod_bin = int(round(mod * ff["fr"] / freq_res))
                bin_idx = target_bin + mod_bin
                if 0 <= bin_idx < N//2:
                    score += spectrum[bin_idx]
        return score
    
    OR_score = score_fault(ff["BPFO"], [1, 2, 3], 0.02, env_mag)  # rule R1
    
    # rule R2
    IR_score = score_fault(ff["BPFI"], [1, 2, 3], 0.02, env_mag)  # rule R2
    
    # rule R3
    B_score = score_fault(ff["BSF"], [1, 2], 0.02, X_mag)  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
