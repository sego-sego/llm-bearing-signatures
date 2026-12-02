import numpy as np
import scipy.signal as signal
import scipy.stats as stats
import scipy.fft as fft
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
    N = len(x)
    # rule preprocessing: Filter accelerometer data
    b, a = signal.butter(4, [50 / fs * 2, 1500 / fs * 2], btype='bandpass')
    x_filtered = signal.filtfilt(b, a, x)
    # rule preprocessing: Compute the RMS value of the signal
    rms = np.sqrt(np.mean(x_filtered**2))

    # rule preprocessing: Calculate the envelope spectrum
    analytic_signal = signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    f, Pxx_env = signal.periodogram(envelope, fs, nfft=N)

    # rule R1, R2, R3: Amplitude of harmonics > 3x RMS
    def score_harmonic(freq, spectrum, rms, tolerance=0.02):
        """Scores based on harmonic amplitude relative to RMS."""
        bin_index = int(freq * N / fs)
        bin_index = max(0, min(bin_index, N - 1))  # Keep index within bounds
        amplitude = Pxx_env[bin_index]
        threshold = 3 * rms
        lower_bound = threshold * (1 - tolerance)
        upper_bound = threshold * (1 + tolerance)
        if lower_bound <= amplitude <= upper_bound:
            return 1.0
        else:
            return 0.0

    score_OR = 0.0
    score_IR = 0.0
    score_B = 0.0

    score_OR += score_harmonic(ff["BPFO"], Pxx_env, rms)
    score_OR += score_harmonic(2 * ff["BPFO"], Pxx_env, rms)
    score_OR += score_harmonic(3 * ff["BPFO"], Pxx_env, rms)

    score_IR += score_harmonic(ff["BPFI"], Pxx_env, rms)
    score_IR += score_harmonic(2 * ff["BPFI"], Pxx_env, rms)
    score_IR += score_harmonic(3 * ff["BPFI"], Pxx_env, rms)

    score_B += score_harmonic(ff["BSF"], Pxx_env, rms)
    score_B += score_harmonic(2 * ff["BSF"], Pxx_env, rms)
    score_B += score_harmonic(3 * ff["BSF"], Pxx_env, rms)
    score_B += score_harmonic(4 * ff["BSF"], Pxx_env, rms)

    # rule R4, R5: Sidebands around fr
    def score_sidebands(freq, spectrum, rms, fr, bpfo, tolerance=0.02):
        """Scores based on sideband amplitude relative to RMS."""
        sideband1_freq = fr - bpfo
        sideband2_freq = fr + bpfo
        bin_index1 = int(sideband1_freq * N / fs)
        bin_index2 = int(sideband2_freq * N / fs)
        bin_index1 = max(0, min(bin_index1, N - 1))
        bin_index2 = max(0, min(bin_index2, N - 1))
        amplitude1 = Pxx_env[bin_index1]
        amplitude2 = Pxx_env[bin_index2]
        threshold = 2 * rms
        lower_bound = threshold * (1 - tolerance)
        upper_bound = threshold * (1 + tolerance)
        if (lower_bound <= amplitude1 <= upper_bound) or (lower_bound <= amplitude2 <= upper_bound):
            return 1.0
        else:
            return 0.0

    # Calculate spectrum for sideband analysis
    f, Pxx = signal.periodogram(x_filtered, fs, nfft=N)

    score_OR += score_sidebands(ff["fr"], Pxx, rms, ff["fr"], ff["BPFO"])
    score_IR += score_sidebands(ff["fr"], Pxx, rms, ff["fr"], ff["BPFI"])

    return {"OR": score_OR, "IR": score_IR, "B": score_B}
