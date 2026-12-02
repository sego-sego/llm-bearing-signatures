import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # Preprocessing: Filter signal
    nyquist = 0.5 * fs
    lowcut = 1.0  # Hz
    highcut = 1000.0  # Hz
    b, a = scipy.signal.butter(4, [lowcut / nyquist, highcut / nyquist], btype='band')
    x_filtered = scipy.signal.filtfilt(b, a, x)  # rule preprocessing

    # Preprocessing: Compute envelope spectrum
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_fft = np.fft.rfft(envelope)
    envelope_fft_abs = np.abs(envelope_fft)  # rule preprocessing

    # Compute spectrum
    x_fft = np.fft.rfft(x_filtered)
    x_fft_abs = np.abs(x_fft)

    # Frequency resolution
    freq_res = fs / len(x)
    freqs = np.fft.rfftfreq(len(x), d=1/fs)

    def score_fault(base_freq, domain, harmonics, modulation=None, tolerance=0.05, factor=2.5):
        scores = []
        base_idx = int(round(base_freq / freq_res))
        tolerance_idx = int(round(tolerance * base_freq / freq_res))
        if domain == "envelope_spectrum":
            spectrum = envelope_fft_abs
        else:
            spectrum = x_fft_abs

        for k in harmonics:
            freq_idx = int(round(k * base_freq / freq_res))
            if freq_idx < len(spectrum):
                if modulation == "fr":
                    sideband1_idx = int(round((ff["fr"] + k * base_freq) / freq_res))
                    sideband2_idx = int(round((ff["fr"] - k * base_freq) / freq_res))
                    if sideband1_idx < len(spectrum):
                        sideband1 = spectrum[sideband1_idx]
                    else:
                        sideband1 = 0
                    if sideband2_idx < len(spectrum):
                        sideband2 = spectrum[sideband2_idx]
                    else:
                        sideband2 = 0
                    sideband_avg = (sideband1 + sideband2) / 2
                    score = sideband_avg / np.mean(spectrum[max(0, base_idx - tolerance_idx):min(len(spectrum), base_idx + tolerance_idx + 1)])
                    scores.append(score)
                else:
                    peak = spectrum[freq_idx]
                    max_other = np.max(np.concatenate((spectrum[max(0, base_idx - tolerance_idx):freq_idx], spectrum[freq_idx + 1:min(len(spectrum), base_idx + tolerance_idx + 1)])))
                    score = peak / max_other if max_other > 0 else 0
                    scores.append(score)
        return max(scores) if scores else 0

    # Rule R1
    OR_score1 = score_fault(ff["BPFO"], "envelope_spectrum", [1, 2, 3], tolerance=0.05, factor=2.5)  # rule R1

    # Rule R2
    OR_score2 = score_fault(ff["BPFO"], "spectrum", [1, 2], modulation="fr", tolerance=0.05, factor=2)  # rule R2

    # Rule R3
    IR_score1 = score_fault(ff["BPFI"], "envelope_spectrum", [1, 2, 3], tolerance=0.05, factor=2.5)  # rule R3

    # Rule R4
    IR_score2 = score_fault(ff["BPFI"], "spectrum", [1, 2], modulation="fr", tolerance=0.05, factor=2)  # rule R4

    # Rule R5
    B_score1 = score_fault(ff["BSF"], "envelope_spectrum", [1, 2, 3], tolerance=0.05, factor=2.5)  # rule R5

    # Rule R6
    B_score2 = score_fault(2 * ff["BSF"], "spectrum", [1], tolerance=0.05, factor=2)  # rule R6

    return {"OR": max(OR_score1, OR_score2), "IR": max(IR_score1, IR_score2), "B": max(B_score1, B_score2)}
