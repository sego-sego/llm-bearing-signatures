import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, fftfreq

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
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a

    def apply_bandpass(x, lowcut, highcut, fs, order=5):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        y = filtfilt(b, a, x)
        return y

    def envelope_spectrum(x):
        analytic_signal = hilbert(x)
        envelope = np.abs(analytic_signal)
        return fft(envelope)

    def harmonic_score(x, base_freq, fs, harmonics):
        n = len(x)
        freqs = fftfreq(n, 1/fs)[:n//2]
        scores = []
        for k in harmonics:
            target_freq = k * base_freq
            idx = np.argmin(np.abs(freqs - target_freq))
            score = np.abs(fft(x)[idx])
            scores.append(score)
        return np.mean(scores)

    def sideband_score(x, base_freq, mod_freq, fs, tolerance=0.02):
        n = len(x)
        freqs = fftfreq(n, 1/fs)[:n//2]
        base_idx = np.argmin(np.abs(freqs - base_freq))
        mod_idx = np.argmin(np.abs(freqs - mod_freq))
        sidebands = [
            freqs[base_idx + mod_idx * (i+1)]
            for i in range(-1, 2)
            if 0 <= base_idx + mod_idx * (i+1) < n//2
        ]
        sideband_scores = [np.abs(fft(x)[np.argmin(np.abs(freqs - sb))]) for sb in sidebands]
        return np.mean(sideband_scores)

    # Apply band-pass filter around BPFO, BPFI, BSF
    filtered_bpfo = apply_bandpass(x, 0.98 * ff["BPFO"], 1.02 * ff["BPFO"], fs)
    filtered_bpfi = apply_bandpass(x, 0.98 * ff["BPFI"], 1.02 * ff["BPFI"], fs)
    filtered_bsf = apply_bandpass(x, 0.98 * ff["BSF"], 1.02 * ff["BSF"], fs)

    # Compute envelope spectrum
    env_bpfo = envelope_spectrum(filtered_bpfo)
    env_bpfi = envelope_spectrum(filtered_bpfi)

    # Compute time-domain statistics (not used in scoring directly)
    stats = np.array([np.mean(x), np.std(x), np.max(x), np.min(x)])

    # Rule 1: Outer race fault detection
    or_harmonics = harmonic_score(filtered_bpfo, ff["BPFO"], fs, [1, 2, 3])  # rule R1
    or_sidebands = sideband_score(filtered_bpfo, ff["BPFO"], ff["fr"], fs)  # rule R1
    score_or = np.max([or_harmonics, or_sidebands])

    # Rule 2: Inner race fault detection
    ir_harmonics = harmonic_score(filtered_bpfi, ff["BPFI"], fs, [1, 2, 3])  # rule R2
    ir_sidebands = sideband_score(filtered_bpfi, ff["BPFI"], ff["fr"], fs)  # rule R2
    score_ir = np.max([ir_harmonics, ir_sidebands])

    # Rule 3: Ball fault detection
    b_harmonics = harmonic_score(filtered_bsf, ff["BSF"], fs, [1, 2])  # rule R3
    b_sidebands = sideband_score(filtered_bsf, ff["BSF"], ff["FTF"], fs)  # rule R3
    score_b = np.max([b_harmonics, b_sidebands])

    # Ensure scores are finite
    score_or = np.nan_to_num(score_or)
    score_ir = np.nan_to_num(score_ir)
    score_b = np.nan_to_num(score_b)

    return {"OR": score_or, "IR": score_ir, "B": score_b}
