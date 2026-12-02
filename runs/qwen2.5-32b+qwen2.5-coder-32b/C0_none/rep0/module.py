import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, ifft, fftshift

def score_segment(x, fs, ff):
    # Preprocessing: apply high-pass filter
    nyquist = 0.5 * fs
    cutoff = 5.0  # arbitrary low-pass cutoff frequency
    b, a = butter(4, cutoff / nyquist, btype='high')
    x_filtered = filtfilt(b, a, x)  # rule preprocessing

    # Preprocessing: compute envelope spectrum
    analytic_signal = hilbert(x_filtered)
    amplitude_envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(amplitude_envelope))
    envelope_spectrum = fftshift(envelope_spectrum)
    freqs = np.fft.fftfreq(len(x), 1/fs)
    freqs = fftshift(freqs)  # rule preprocessing

    # Preprocessing: compute time-domain statistics
    mean_abs = np.mean(np.abs(x_filtered))  # rule preprocessing

    # Function to calculate the score based on given rules
    def calculate_score(base_freq, harmonics, spectrum, tolerance=0.02):
        score = 0.0
        base_bin = int(np.round(base_freq / (fs / len(x))))
        for k in harmonics:
            target_freq = k * base_freq
            lower_bound = int(np.round((target_freq * (1 - tolerance)) / (fs / len(x))))
            upper_bound = int(np.round((target_freq * (1 + tolerance)) / (fs / len(x))))
            if lower_bound < 0:
                lower_bound = 0
            if upper_bound >= len(spectrum):
                upper_bound = len(spectrum) - 1
            score += np.max(spectrum[lower_bound:upper_bound + 1])
        score /= len(harmonics)
        score /= (mean_abs + 1e-6)  # guard against division by zero
        return score

    # Rule R1: Outer Race fault
    OR_score = calculate_score(ff["BPFO"], [1, 2, 3], envelope_spectrum)  # rule R1

    # Rule R2: Inner Race fault (envelope spectrum)
    IR_score_env = calculate_score(ff["BPFI"], [1, 2, 3], envelope_spectrum)  # rule R2

    # Rule R3: Ball fault
    B_score = calculate_score(ff["BSF"], [1, 2, 3], envelope_spectrum)  # rule R3

    # Rule R4: Inner Race fault (spectrum)
    spectrum = np.abs(fft(x_filtered))
    spectrum = fftshift(spectrum)
    IR_score_spec = calculate_score(ff["FTF"], [1, 2, 3], spectrum)  # rule R4

    # Combine IR scores from envelope and spectrum
    IR_score = max(IR_score_env, IR_score_spec)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
