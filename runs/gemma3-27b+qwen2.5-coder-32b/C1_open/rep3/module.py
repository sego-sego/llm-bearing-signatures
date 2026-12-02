import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a

    def bandpass_filter(data, lowcut, highcut, fs):
        b, a = butter_bandpass(lowcut, highcut, fs)
        y = filtfilt(b, a, data)
        return y

    def envelope_demodulation(data):
        analytic_signal = hilbert(data)
        envelope = np.abs(analytic_signal)
        return envelope

    def calculate_spectrum(data, fs):
        n = len(data)
        spectrum = rfft(data)
        freqs = rfftfreq(n, d=1/fs)
        return spectrum, freqs

    def score_fault(base_freq, harmonics, spectrum, freqs, tolerance=0.02, threshold=3):
        score = 0
        baseline = np.mean(np.abs(spectrum))
        for h in harmonics:
            f_target = h * base_freq
            idx = np.argmin(np.abs(freqs - f_target))
            f_nearest = freqs[idx]
            if abs(f_nearest - f_target) < f_target * tolerance:
                score += max(0, np.abs(spectrum[idx]) / baseline - threshold)
        return score

    # rule preprocessing
    x = bandpass_filter(x, 0.5 * ff["fr"], 1.5 * ff["BPFO"], fs)  # rule 1
    envelope = envelope_demodulation(x)  # rule 3
    spectrum_env, freqs_env = calculate_spectrum(envelope, fs)  # rule 4
    spectrum, freqs = calculate_spectrum(x, fs)

    # rule R1
    OR_score = score_fault(ff["BPFO"], [1, 2, 3], spectrum_env, freqs_env, tolerance=0.02, threshold=3)

    # rule R2
    IR_score = score_fault(ff["BPFI"], [1, 2, 3], spectrum_env, freqs_env, tolerance=0.02, threshold=3)

    # rule R3
    B_score_bsf = score_fault(ff["BSF"], [1, 2, 3], spectrum_env, freqs_env, tolerance=0.02, threshold=3)
    B_score_ftf = score_fault(ff["FTF"], [1, 2, 3], spectrum, freqs, tolerance=0.02, threshold=2)
    B_score = B_score_bsf + B_score_ftf

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
