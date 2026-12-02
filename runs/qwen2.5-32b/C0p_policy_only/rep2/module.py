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

    def apply_bandpass(x, fs, lowcut, highcut):
        b, a = butter_bandpass(lowcut, highcut, fs, order=5)
        y = filtfilt(b, a, x)
        return y

    def compute_envelope_spectrum(x):
        analytic_signal = hilbert(x)
        amplitude_envelope = np.abs(analytic_signal)
        return fft(amplitude_envelope)

    def compute_harmonic_scores(spectrum, freq, fs, harmonic_range, tolerance=0.02):
        score = 0
        for k in range(1, harmonic_range + 1):
            freq_bin = int(k * freq / (fs / len(spectrum)))
            tol_bin = int(tolerance * freq / (fs / len(spectrum)))
            for i in range(freq_bin - tol_bin, freq_bin + tol_bin + 1):
                if 0 <= i < len(spectrum):
                    score += np.abs(spectrum[i])
        return score

    def compute_sideband_scores(spectrum, base_freq, mod_freq, fs, tolerance=0.02):
        score = 0
        mod_bin = int(mod_freq / (fs / len(spectrum)))
        tol_bin = int(tolerance * mod_freq / (fs / len(spectrum)))
        base_bin = int(base_freq / (fs / len(spectrum)))
        for i in range(-tol_bin, tol_bin + 1):
            sideband_bin = base_bin + i * mod_bin
            if 0 <= sideband_bin < len(spectrum):
                score += np.abs(spectrum[sideband_bin])
        return score

    # Apply band-pass filter to isolate frequency band of interest
    lowcut = 0.8 * min(ff.values())
    highcut = 1.2 * max(ff.values())
    filtered_x = apply_bandpass(x, fs, lowcut, highcut)  # rule preprocessing

    # Compute envelope spectrum
    envelope_spectrum = compute_envelope_spectrum(filtered_x)  # rule preprocessing

    # Compute time-domain statistics (omitted for brevity)

    # Rule 1: Outer race fault
    or_score = compute_harmonic_scores(envelope_spectrum, ff["BPFO"], fs, 3)  # rule R1
    or_sideband_score = compute_sideband_scores(envelope_spectrum, ff["BPFO"], ff["fr"], fs)  # rule R1

    # Rule 2: Inner race fault
    ir_score = compute_harmonic_scores(envelope_spectrum, ff["BPFI"], fs, 3)  # rule R2
    ir_sideband_score = compute_sideband_scores(envelope_spectrum, ff["BPFI"], ff["fr"], fs)  # rule R2

    # Rule 3: Ball fault
    spectrum = fft(x)
    b_score = compute_harmonic_scores(spectrum, ff["BSF"], fs, 3)  # rule R3
    b_sideband_score = compute_sideband_scores(spectrum, ff["BSF"], ff["fr"], fs)  # rule R3

    # Combine scores
    or_final_score = (or_score + or_sideband_score) / (np.mean(np.abs(envelope_spectrum)) + 1e-9)  # rule R1
    ir_final_score = (ir_score + ir_sideband_score) / (np.mean(np.abs(envelope_spectrum)) + 1e-9)  # rule R2
    b_final_score = (b_score + b_sideband_score) / (np.mean(np.abs(spectrum)) + 1e-9)  # rule R3

    return {"OR": or_final_score, "IR": ir_final_score, "B": b_final_score}
