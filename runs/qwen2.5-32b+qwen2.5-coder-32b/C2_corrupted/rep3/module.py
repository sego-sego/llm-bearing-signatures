import numpy as np
from scipy.signal import hilbert, butter, filtfilt
from scipy.stats import kurtosis
import scipy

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
    # Preprocessing: Band-pass filtering using spectral kurtosis
    f, Pxx = compute_spectral_kurtosis(x, fs)  # rule preprocessing
    bp_frequencies = [ff["BPFO"], ff["BPFI"], ff["BSF"]]
    bp_frequencies.sort()
    fmin, fmax = bp_frequencies[0] / 2, bp_frequencies[-1] * 2
    b, a = butter(4, [fmin, fmax], btype='band', fs=fs)
    x_filtered = filtfilt(b, a, x)  # rule preprocessing

    # Preprocessing: Envelope analysis using high-frequency resonance technique
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)  # rule preprocessing

    # Generate envelope spectrum using Hilbert transform
    f_env, Pxx_env = compute_spectral_kurtosis(envelope, fs)  # rule preprocessing

    # Rule R1: Outer Race Fault
    OR_score = compute_fault_score(Pxx_env, f_env, ff["BPFO"], ff["fr"], fs)  # rule R1

    # Rule R2: Inner Race Fault
    IR_score = compute_fault_score(Pxx_env, f_env, ff["BPFI"], ff["fr"], fs)  # rule R2

    # Rule R3: Ball Fault
    B_score = compute_fault_score(Pxx_env, f_env, ff["BSF"], ff["FTF"], fs)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

def compute_spectral_kurtosis(x, fs):
    n = len(x)
    f, Pxx = scipy.signal.welch(x, fs, nperseg=n, noverlap=0, return_onesided=True)
    Pxx = Pxx.reshape(-1, 1)
    kurt = kurtosis(Pxx, axis=0, fisher=False)
    kurt_filter = np.exp((kurt - np.max(kurt)) / np.std(kurt))
    Pxx_filtered = Pxx.flatten() * kurt_filter
    return f, Pxx_filtered

def compute_fault_score(Pxx_env, f_env, base_freq, modulation_freq, fs):
    freq_res = fs / len(Pxx_env)
    harmonic_indices = [int(round(k * base_freq / freq_res)) for k in range(1, 4)]
    modulation_indices = [int(round(modulation_freq / freq_res)) for _ in harmonic_indices]
    baseline = np.median(Pxx_env)
    score = 0
    for hi, mi in zip(harmonic_indices, modulation_indices):
        for offset in [-1, 0, 1]:
            index = hi + offset * mi
            if 0 <= index < len(Pxx_env):
                if Pxx_env[index] > 10 * baseline:
                    score += 1
    return score
