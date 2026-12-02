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
    # rule preprocessing: bandpass filter
    f_low = 100.0  # Lower cutoff frequency, Hz
    f_high = 10000.0 # Upper cutoff frequency, Hz
    b, a = signal.butter(4, [f_low / fs, f_high / fs], 'bandpass') # Normalise by fs
    filtered_x = signal.filtfilt(b, a, x)

    # rule preprocessing: envelope detection
    envelope = np.abs(signal.hilbert(filtered_x))

    # rule preprocessing: power spectrum of the envelope signal
    N = len(envelope)
    yf = fft.fft(envelope)
    xf = fft.fftfreq(N, 1 / fs)
    power_spectrum = np.abs(yf)**2

    # Helper function to calculate score based on frequency and spectrum
    def calculate_score(base_frequency, spectrum, fs):
        """Calculates a score based on the amplitude of the base frequency and its harmonics."""
        # Find the index of the base frequency
        bin_index = int(round(base_frequency / (fs / N)))
        # Ensure the index is within the bounds of the spectrum
        bin_index = max(0, min(bin_index, N // 2))  # Limit to positive frequencies
        
        # Calculate the amplitude at the base frequency
        amplitude = spectrum[bin_index]

        # Calculate the median amplitude of the baseline spectrum
        # Consider a frequency range around the base frequency
        range_width = 50  # Hz
        start_freq = base_frequency - range_width
        end_freq = base_frequency + range_width
        start_bin = int(round(start_freq / (fs / N)))
        end_bin = int(round(end_freq / (fs / N)))

        start_bin = max(0, start_bin)
        end_bin = min(N // 2, end_bin)
        
        baseline_amplitudes = spectrum[start_bin:end_bin]
        median_amplitude = np.median(baseline_amplitudes)
        
        # Avoid division by zero
        if median_amplitude == 0:
            return 0.0

        # Calculate the score based on the condition
        if amplitude >= 3 * median_amplitude:
            return 1.0
        else:
            return 0.0

    # rule R1: OR, BPFO
    score_OR_BPFO = calculate_score(ff["BPFO"], power_spectrum, fs)

    # rule R2: IR, BPFI
    score_IR_BPFI = calculate_score(ff["BPFI"], power_spectrum, fs)

    # rule R3: B, BSF
    score_B_BSF = calculate_score(ff["BSF"], power_spectrum, fs)

    # rule R4: OR, sidebands around fr
    score_OR_sidebands = 0.0
    for k in range(1, 4):  # Check for 1x, 2x, 3x sidebands
        f_lower = ff["fr"] * k - ff["BPFO"]
        f_upper = ff["fr"] * k + ff["BPFO"]
        bin_lower = int(round(f_lower / (fs / N)))
        bin_upper = int(round(f_upper / (fs / N)))
        bin_lower = max(0, min(bin_lower, N // 2))
        bin_upper = max(0, min(bin_upper, N // 2))
        
        if bin_lower < N // 2 and bin_upper < N // 2:
            sideband_amplitude = np.mean(power_spectrum[bin_lower:bin_upper])
            std_dev = np.std(power_spectrum[:N//2])
            if std_dev > 0 and sideband_amplitude >= 2 * std_dev:
                score_OR_sidebands = 1.0
                break  # Stop after finding one significant sideband

    # Combine scores
    OR_score = score_OR_BPFO + score_OR_sidebands
    IR_score = score_IR_BPFI
    B_score = score_B_BSF

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
