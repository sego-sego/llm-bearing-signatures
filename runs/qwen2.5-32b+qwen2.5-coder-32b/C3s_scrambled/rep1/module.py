import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, ifft

def score_segment(x, fs, ff):
    # rule preprocessing
    nyquist = 0.5 * fs
    highpass_cutoff = 2 * ff["fr"] / nyquist
    b, a = butter(4, highpass_cutoff, btype='high', analog=False)
    x_filtered = filtfilt(b, a, x)  # rule preprocessing

    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope)) / len(envelope)  # rule preprocessing

    cepstrum = np.abs(ifft(np.log(envelope_spectrum))) / len(envelope_spectrum)  # rule preprocessing

    freqs = np.fft.fftfreq(len(x), 1/fs)
    freq_idx = {k: np.argmin(np.abs(freqs - v)) for k, v in ff.items()}  # convert Hz to bin indices

    def harmonic_score(base_freq_idx, harmonics, modulation_freq_idx=None, tolerance=0.02):
        score = 0
        for k in harmonics:
            target_freq_idx = int(round(k * base_freq_idx))
            lower_bound = int(round(target_freq_idx * (1 - tolerance)))
            upper_bound = int(round(target_freq_idx * (1 + tolerance)))
            lower_bound = max(lower_bound, 0)
            upper_bound = min(upper_bound, len(freqs) // 2)
            score += np.max(envelope_spectrum[lower_bound:upper_bound + 1])
            if modulation_freq_idx:
                modulated_freq_idx = int(round(target_freq_idx + freq_idx["fr"]))
                lower_bound_mod = int(round(modulated_freq_idx * (1 - tolerance)))
                upper_bound_mod = int(round(modulated_freq_idx * (1 + tolerance)))
                lower_bound_mod = max(lower_bound_mod, 0)
                upper_bound_mod = min(upper_bound_mod, len(freqs) // 2)
                score += np.max(envelope_spectrum[lower_bound_mod:upper_bound_mod + 1])
        return score

    OR_score = harmonic_score(freq_idx["BPFO"], [1, 2, 3], freq_idx["fr"])  # rule R1
    IR_score = harmonic_score(freq_idx["BPFI"], [1, 2, 3], freq_idx["fr"])  # rule R2
    B_score = harmonic_score(freq_idx["BSF"], [1, 2, 3], freq_idx["FTF"])  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
