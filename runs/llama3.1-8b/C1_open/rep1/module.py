import numpy as np
from scipy import signal, fft

def score_segment(x, fs, ff):
    # rule "preprocessing"
    nyq = 0.5 * fs
    lowcut = 10 * nyq  # accelerometer resonance
    highcut = 0.98  # set highcut to a value between 0 and 1
    b, a = signal.butter(4, highcut, btype='low')
    x = signal.filtfilt(b, a, x)

    # rule "preprocessing"
    t = np.arange(len(x)) / fs
    omega = 2 * np.pi * ff["fr"]
    idx = np.round(t * omega).astype(int)
    idx = np.clip(idx, 0, len(x) - 1)
    x_res = np.zeros(len(x))
    x_res[idx] = x[idx]
    x = x_res

    # rule "preprocessing"
    x = np.mean(x, axis=1, keepdims=True) - x

    # rule "preprocessing"
    kurtosis = signal.kurtosis(x, axis=1, flatness=False, nan_policy='propagate')
    k = 5  # number of bins to consider
    kurtosis_sorted = np.sort(kurtosis, axis=1)
    kurtosis_threshold = kurtosis_sorted[:, k - 1]
    b, a = signal.butter(4, (ff["fr"] + 2 * ff["BPFO"]) / nyq, btype='band')
    x = signal.filtfilt(b, a, x, axis=1)
    b, a = signal.butter(4, (ff["fr"] - 2 * ff["BPFO"]) / nyq, btype='band')
    x = signal.filtfilt(b, a, x, axis=1)
    kurtosis_threshold = kurtosis_threshold[kurtosis > kurtosis_threshold]

    # rule R1
    f = fft.fft(x, axis=0)
    S = np.abs(f) ** 2
    S_env = np.abs(np.fft.fft(np.abs(x), axis=0)) ** 2
    idx = np.argmax(S_env)
    S_env = S_env[idx] / np.max(S_env)
    S = S[idx] / np.max(S_env)
    if ff["BPFO"] != 0:
        S[2 * np.round(ff["BPFO"] / (fs / len(x))).astype(int)] /= 2.5
        S[3 * np.round(ff["BPFO"] / (fs / len(x))).astype(int)] /= 2.5
    if S_env > 0.02 and S[2 * np.round(ff["BPFO"] / (fs / len(x))).astype(int)] > 0 and S[3 * np.round(ff["BPFO"] / (fs / len(x))).astype(int)] > 0:
        return {"OR": S[2 * np.round(ff["BPFO"] / (fs / len(x))).astype(int)], "IR": 0, "B": 0}

    # rule R2
    f = fft.fft(x, axis=0)
    S = np.abs(f) ** 2
    if ff["BPFI"] != 0:
        S[2 * np.round(ff["BPFI"] / (fs / len(x))).astype(int)] /= 3
        S[3 * np.round(ff["BPFI"] / (fs / len(x))).astype(int)] /= 3
    if S_env > 0.02 and S[2 * np.round(ff["BPFI"] / (fs / len(x))).astype(int)] > 0 and S[3 * np.round(ff["BPFI"] / (fs / len(x))).astype(int)] > 0:
        return {"OR": 0, "IR": S[2 * np.round(ff["BPFI"] / (fs / len(x))).astype(int)], "B": 0}

    # rule R3
    x_c = np.fft.fft(np.log(np.abs(x)), axis=0)
    if ff["BSF"] != 0:
        x_c[2 * np.round(ff["BSF"] / (fs / len(x))).astype(int)] /= 2
    if kurtosis[idx] > 3 and S_env > 0.02 and np.abs(x_c[2 * np.round(ff["BSF"] / (fs / len(x))).astype(int)]) > 0:
        return {"OR": 0, "IR": 0, "B": np.abs(x_c[2 * np.round(ff["BSF"] / (fs / len(x))).astype(int)])}

    return {"OR": 0, "IR": 0, "B": 0}
