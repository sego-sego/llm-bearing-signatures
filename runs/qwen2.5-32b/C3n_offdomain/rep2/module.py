import numpy as np
from scipy.signal import hilbert, find_peaks
from scipy.stats import kurtosis
from scipy.fft import fft, fftfreq

def score_segment(x, fs, ff):
    N = len(x)
    freq_res = fs / N
    X = fft(x)
    freqs = fftfreq(N, 1/fs)[:N//2]
    
    # Compute envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    env_X = fft(envelope)
    
    # Precompute harmonic indices and sidebands for efficiency
    def get_indices(freq, harmonics, tolerance):
        indices = []
        for k in harmonics:
            f_target = k * freq
            idx_min = max(0, int((f_target - tolerance * f_target) / freq_res))
            idx_max = min(N, int((f_target + tolerance * f_target) / freq_res))
            indices.extend(range(idx_min, idx_max))
        return indices
    
    # Rule R1: Outer race fault detection
    harmonic_indices_OR = get_indices(ff["BPFO"], [1, 2, 3], 0.02)  # rule R1
    sideband_indices_OR = [idx + int(ff["fr"] / freq_res) for idx in harmonic_indices_OR]
    sideband_indices_OR = [idx for idx in sideband_indices_OR if idx < N//2]
    OR_score = np.mean(np.abs(env_X[harmonic_indices_OR])) + np.mean(np.abs(env_X[sideband_indices_OR]))
    
    # Rule R2: Inner race fault detection
    harmonic_indices_IR = get_indices(ff["BPFI"], [1, 2, 3], 0.02)  # rule R2
    sideband_indices_IR = [idx + int(ff["fr"] / freq_res) for idx in harmonic_indices_IR]
    sideband_indices_IR = [idx for idx in sideband_indices_IR if idx < N//2]
    IR_score = np.mean(np.abs(env_X[harmonic_indices_IR])) + np.mean(np.abs(env_X[sideband_indices_IR]))
    
    # Rule R3: Ball fault detection (BSF)
    harmonic_indices_B1 = get_indices(ff["BSF"], [1, 2, 3], 0.02)  # rule R3
    sideband_indices_B1 = [idx + int(ff["FTF"] / freq_res) for idx in harmonic_indices_B1]
    sideband_indices_B1 = [idx for idx in sideband_indices_B1 if idx < N//2]
    B1_score = np.mean(np.abs(X[harmonic_indices_B1])) + np.mean(np.abs(X[sideband_indices_B1]))
    
    # Rule R4: Ball fault detection (2*BSF)
    harmonic_indices_B2 = get_indices(2 * ff["BSF"], [1, 2, 3], 0.02)  # rule R4
    sideband_indices_B2 = [idx + int(ff["FTF"] / freq_res) for idx in harmonic_indices_B2]
    sideband_indices_B2 = [idx for idx in sideband_indices_B2 if idx < N//2]
    B2_score = np.mean(np.abs(X[harmonic_indices_B2])) + np.mean(np.abs(X[sideband_indices_B2]))
    
    # Rule R5: Kurtosis-based fault detection
    kurtosis_score = kurtosis(x)  # rule R5
    
    # Combine scores
    B_score = B1_score + B2_score
    scores = {"OR": OR_score, "IR": IR_score, "B": B_score}
    
    return scores
