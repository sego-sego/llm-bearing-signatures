import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq, irfft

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
    # rule preprocessing
    # Step 1: Resample the signal at constant angular increments
    theta = np.cumsum(np.abs(np.diff(np.unwrap(np.angle(hilbert(x)))))) % (2 * np.pi)
    theta = np.concatenate([[0], theta])
    x_resampled = np.interp(np.linspace(0, 2 * np.pi, num=len(x)), theta, x)

    # Step 2: Apply band-pass filtering based on kurtosis
    def kurtosis_bandpass(x, fs):
        f = rfftfreq(len(x), 1/fs)
        X = rfft(x)
        kurt = np.abs(X)**4 / (np.abs(X)**2).mean()**2
        peak_freqs = f[np.argsort(kurt)[-3:]]  # Top 3 kurtosis frequencies
        f1, f2 = np.min(peak_freqs), np.max(peak_freqs)
        if f1 <= 0 or f2 <= 0 or f1 >= f2:
            return x  # Return original signal if frequencies are invalid
        b, a = butter(4, [f1, f2], btype='band', fs=fs)
        return filtfilt(b, a, x)

    x_filtered = kurtosis_bandpass(x_resampled, fs)

    # Step 3: Perform envelope analysis
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(rfft(envelope))
    f = rfftfreq(len(envelope), 1/fs)

    # rule R1
    OR_score = 0
    base_freq = ff["BPFO"]
    for k in range(1, 4):
        freq = k * base_freq
        idx = np.argmin(np.abs(f - freq))
        sidebands = [idx + int(round(ff["fr"] * n / fs * len(f))) for n in range(-1, 2)]
        sidebands = [s for s in sidebands if 0 <= s < len(envelope_spectrum)]
        OR_score += np.sum(envelope_spectrum[sidebands]) if sidebands else 0

    # rule R2
    IR_score = 0
    base_freq = ff["BPFI"]
    for k in range(1, 4):
        freq = k * base_freq
        idx = np.argmin(np.abs(f - freq))
        sidebands = [idx + int(round(ff["fr"] * n / fs * len(f))) for n in range(-1, 2)]
        sidebands = [s for s in sidebands if 0 <= s < len(envelope_spectrum)]
        IR_score += np.sum(envelope_spectrum[sidebands]) if sidebands else 0

    # rule R3
    B_score = 0
    base_freq = 2 * ff["BSF"]
    for k in range(1, 4):
        freq = k * base_freq
        idx = np.argmin(np.abs(f - freq))
        sidebands = [idx + int(round(ff["fr"] * n / fs * len(f))) for n in range(-1, 2)]
        sidebands = [s for s in sidebands if 0 <= s < len(envelope_spectrum)]
        B_score += np.sum(envelope_spectrum[sidebands]) if sidebands else 0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
