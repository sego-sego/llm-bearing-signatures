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

    def apply_bandpass(x, lowcut, highcut, fs):
        b, a = butter_bandpass(lowcut, highcut, fs)
        return filtfilt(b, a, x)

    def compute_envelope_spectrum(x, fs):
        analytic_signal = hilbert(x)
        amplitude_envelope = np.abs(analytic_signal)
        return rfft(amplitude_envelope), rfftfreq(len(x), 1/fs)

    def compute_spectrum(x, fs):
        return rfft(x), rfftfreq(len(x), 1/fs)

    def score_fault(spectrum, freqs, base_freq, harmonics, modulation_freq, tolerance):
        score = 0.0
        base_index = np.argmin(np.abs(freqs - base_freq))
        for k in harmonics:
            target_freq = k * base_freq
            lower_bound = target_freq * (1 - tolerance)
            upper_bound = target_freq * (1 + tolerance)
            lower_index = np.argmin(np.abs(freqs - lower_bound))
            upper_index = np.argmin(np.abs(freqs - upper_bound))
            harmonic_power = np.max(spectrum[lower_index:upper_index+1])
            score += harmonic_power
            if modulation_freq is not None:
                sideband_freqs = [target_freq - modulation_freq, target_freq + modulation_freq]
                for sideband_freq in sideband_freqs:
                    lower_bound = sideband_freq * (1 - tolerance)
                    upper_bound = sideband_freq * (1 + tolerance)
                    lower_index = np.argmin(np.abs(freqs - lower_bound))
                    upper_index = np.argmin(np.abs(freqs - upper_bound))
                    sideband_power = np.max(spectrum[lower_index:upper_index+1])
                    score += sideband_power
        return score

    # rule preprocessing
    lowcut = 0.5 * min(ff.values())
    highcut = 2 * max(ff.values())
    x_filtered = apply_bandpass(x, lowcut, highcut, fs)
    envelope_spectrum, freqs = compute_envelope_spectrum(x_filtered, fs)
    spectrum, _ = compute_spectrum(x_filtered, fs)

    # rule R1
    OR_score = score_fault(envelope_spectrum, freqs, ff["BPFO"], [1, 2, 3], ff["fr"], 0.02)
    # rule R2
    IR_score = score_fault(envelope_spectrum, freqs, ff["BPFI"], [1, 2, 3], ff["fr"], 0.02)
    # rule R3
    B_score = score_fault(spectrum, freqs, ff["BSF"], [1, 2, 3], ff["FTF"], 0.02)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
