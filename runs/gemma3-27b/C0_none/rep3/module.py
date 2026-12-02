import numpy as np
import scipy.signal
import scipy.stats
import scipy.fft
import math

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
    n = len(x)
    # rule preprocessing: Filter signal
    b, a = scipy.signal.butter(10, 1000/(fs/2), btype='highpass')  # Use butter instead of butterworth
    x_filtered = scipy.signal.filtfilt(b, a, x)

    # rule preprocessing: Compute envelope spectrum
    envelope = scipy.signal.hilbert(x_filtered)
    abs_envelope = np.abs(envelope)
    # rule R1, R3, R5: 1x and harmonics
    def score_harmonic(f, spectrum, std_dev, tolerance=0.02):
        """Scores the presence of a frequency and its harmonics in a spectrum."""
        score = 0.0
        for k in range(1, 6):
            bin_index = int(k * f / (fs / n))
            if 0 <= bin_index < n:
                amplitude = spectrum[bin_index]
                threshold = 3 * std_dev
                if amplitude > threshold * (1 - tolerance):
                    score += amplitude / threshold
        return score

    # Envelope spectrum std dev calculation.
    env_spectrum = np.abs(scipy.fft.fft(abs_envelope))
    env_spectrum_mean = np.mean(env_spectrum)
    env_spectrum_std = np.std(env_spectrum)
    if env_spectrum_std == 0:
        env_spectrum_std = 1e-9  # Guard against zero standard deviation

    # rule R1: OR, BPFO
    score_or = score_harmonic(ff["BPFO"], env_spectrum, env_spectrum_std)
    # rule R3: IR, BPFI
    score_ir = score_harmonic(ff["BPFI"], env_spectrum, env_spectrum_std)
    # rule R5: B, BSF
    score_b = score_harmonic(ff["BSF"], env_spectrum, env_spectrum_std)

    # rule R2, R4: Sidebands on spectrum
    def score_sidebands(f, spectrum, std_dev, tolerance=0.02):
        """Scores the presence of sidebands around a base frequency."""
        score = 0.0
        for k in range(1, 3):
            bin_positive = int((f + k * ff["BPFO"]) / (fs / n))
            bin_negative = int((f - k * ff["BPFO"]) / (fs / n))

            if 0 <= bin_positive < n:
                amplitude_positive = spectrum[bin_positive]
                if amplitude_positive > 2 * std_dev * (1 - tolerance):
                    score += amplitude_positive / (2 * std_dev)

            if 0 <= bin_negative < n:
                amplitude_negative = spectrum[bin_negative]
                if amplitude_negative > 2 * std_dev * (1 - tolerance):
                    score += amplitude_negative / (2 * std_dev)
        return score

    # Spectrum std dev calculation.
    spectrum = np.abs(scipy.fft.fft(x_filtered))
    spectrum_mean = np.mean(spectrum)
    spectrum_std = np.std(spectrum)
    if spectrum_std == 0:
        spectrum_std = 1e-9  # Guard against zero standard deviation

    # rule R2: OR, BPFO sidebands on fr
    score_or += score_sidebands(ff["fr"], spectrum, spectrum_std)
    # rule R4: IR, BPFI sidebands on fr
    score_ir += score_sidebands(ff["fr"], spectrum, spectrum_std)

    # rule R6: B, 2*BSF
    score_b += 0 if spectrum[int(2 * ff["BSF"] / (fs / n))] < 2 * spectrum_std else spectrum[int(2 * ff["BSF"] / (fs / n))] / (2 * spectrum_std)

    return {"OR": score_or, "IR": score_ir, "B": score_b}
