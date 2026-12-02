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
    n = len(x)
    # rule preprocessing: high-pass filter
    sos = signal.butter(10, 10, 'highpass', fs=fs, output='sos')
    x_filtered = signal.sosfilt(sos, x)
    # rule preprocessing: RMS value
    rms = np.sqrt(np.mean(x_filtered**2))
    # rule preprocessing: envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    N = n
    T = 1.0 / fs
    xf = np.fft.fftfreq(N, T)
    yf = np.fft.fft(envelope)
    abs_yf = np.abs(yf)
    
    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # helper function to calculate energy in a frequency band
    def energy_in_band(freq, bandwidth, spectrum):
        """Calculates energy within a specified bandwidth around a given frequency."""
        bin_width = fs / n
        lower_bin = int(freq / bin_width)
        upper_bin = int((freq + bandwidth) / bin_width)
        # Ensure indices are within bounds
        lower_bin = max(0, lower_bin)
        upper_bin = min(n, upper_bin)
        return np.sum(np.abs(spectrum[lower_bin:upper_bin])**2)

    # R1: OR, envelope spectrum, BPFO harmonics
    for harm in range(1, 4):
        bpfo_freq = ff["BPFO"] * harm
        energy = energy_in_band(bpfo_freq, 2 * ff["fr"], abs_yf) #tolerance is included in bandwidth
        if energy > 2 * rms:
            scores["OR"] += 1.0
    # R2: IR, envelope spectrum, BPFI harmonics
    for harm in range(1, 4):
        bpfi_freq = ff["BPFI"] * harm
        energy = energy_in_band(bpfi_freq, 2 * ff["fr"], abs_yf) #tolerance is included in bandwidth
        if energy > 2 * rms:
            scores["IR"] += 1.0
    # R3: B, envelope spectrum, BSF harmonics
    for harm in range(1, 5):
        bsf_freq = ff["BSF"] * harm
        energy = energy_in_band(bsf_freq, 2 * ff["fr"], abs_yf) #tolerance is included in bandwidth
        if energy > 2 * rms:
            scores["B"] += 1.0

    # R4: OR, spectrum, BPFO
    energy_bpfo = energy_in_band(ff["BPFO"], 1.5 * ff["BPFO"], abs_yf)
    baseline_energy = energy_in_band(ff["fr"], 1.5 * ff["fr"], abs_yf)
    if baseline_energy > 0 and energy_bpfo > 1.5 * baseline_energy: # guard division by zero
        scores["OR"] += 0.5
    # R5: IR, spectrum, BPFI
    energy_bpfi = energy_in_band(ff["BPFI"], 1.5 * ff["BPFI"], abs_yf)
    if baseline_energy > 0 and energy_bpfi > 1.5 * baseline_energy: # guard division by zero
        scores["IR"] += 0.5
    # R6: B, spectrum, BSF
    energy_bsf = energy_in_band(ff["BSF"], 1.5 * ff["BSF"], abs_yf)
    if baseline_energy > 0 and energy_bsf > 1.5 * baseline_energy: # guard division by zero
        scores["B"] += 0.5

    return scores
