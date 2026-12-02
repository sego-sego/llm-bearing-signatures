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
    # rule preprocessing: Filter signal
    sos = signal.butter(10, 1000, 'highpass', fs=fs, output='sos')  # High-pass filter to remove low-frequency noise
    x_filtered = signal.sosfilt(sos, x)

    # rule preprocessing: Compute envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    # rule preprocessing: Compute FFT spectrum
    xf = fft.fft(x_filtered)
    xf_mag = np.abs(xf) / n
    freqs = np.fft.fftfreq(n, 1 / fs)

    # rule preprocessing: Compute cepstrum
    cepstrum = np.fft.fft(np.log(xf_mag + 1e-9))  # Add small value to avoid log(0)
    
    def baseline_amplitude(freq, width):
        # Estimate baseline amplitude as the average spectrum level around the frequency
        lower_bound = max(0, int(freq * (1 - 0.02) / (fs / n)))
        upper_bound = min(n // 2, int(freq * (1 + 0.02) / (fs / n)))
        return np.mean(xf_mag[lower_bound:upper_bound])

    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # R1: OR, BPFO, envelope_spectrum
    bpfo = ff["BPFO"]
    bpfo_idx = int(bpfo / (fs / n))
    bpfo_mag = xf_mag[bpfo_idx]
    baseline_amp = baseline_amplitude(bpfo, 0.04 * bpfo)
    if baseline_amp > 0:
        if bpfo_mag >= 3 * baseline_amp:
            scores["OR"] += 1.0  # rule R1

    # R2: OR, BPFO, spectrum
    fr = ff["fr"]
    for k in [1, 2]:
        sideband_freq1 = fr + k * bpfo
        sideband_freq2 = fr - k * bpfo
        sideband_idx1 = int(sideband_freq1 / (fs / n))
        sideband_idx2 = int(sideband_freq2 / (fs / n))

        sideband_mag1 = xf_mag[sideband_idx1] if 0 <= sideband_idx1 < n // 2 else 0.0
        sideband_mag2 = xf_mag[sideband_idx2] if 0 <= sideband_idx2 < n // 2 else 0.0
        baseline_amp = baseline_amplitude(fr, 0.04 * fr)
        if baseline_amp > 0:
            if sideband_mag1 >= 2 * baseline_amp or sideband_mag2 >= 2 * baseline_amp:
                scores["OR"] += 0.7 # rule R2

    # R3: IR, BPFI, envelope_spectrum
    bpfi = ff["BPFI"]
    bpfi_idx = int(bpfi / (fs / n))
    bpfi_mag = xf_mag[bpfi_idx]
    baseline_amp = baseline_amplitude(bpfi, 0.04 * bpfi)
    if baseline_amp > 0:
        if bpfi_mag >= 3 * baseline_amp:
            scores["IR"] += 1.0  # rule R3

    # R4: IR, BPFI, spectrum
    for k in [1, 2]:
        sideband_freq1 = fr + k * bpfi
        sideband_freq2 = fr - k * bpfi
        sideband_idx1 = int(sideband_freq1 / (fs / n))
        sideband_idx2 = int(sideband_freq2 / (fs / n))

        sideband_mag1 = xf_mag[sideband_idx1] if 0 <= sideband_idx1 < n // 2 else 0.0
        sideband_mag2 = xf_mag[sideband_idx2] if 0 <= sideband_idx2 < n // 2 else 0.0
        baseline_amp = baseline_amplitude(fr, 0.04 * fr)
        if baseline_amp > 0:
            if sideband_mag1 >= 2 * baseline_amp or sideband_mag2 >= 2 * baseline_amp:
                scores["IR"] += 0.7 # rule R4

    # R5: B, BSF, envelope_spectrum
    bsf = ff["BSF"]
    bsf_idx = int(bsf / (fs / n))
    bsf_mag = xf_mag[bsf_idx]
    baseline_amp = baseline_amplitude(bsf, 0.04 * bsf)
    if baseline_amp > 0:
        if bsf_mag >= 3 * baseline_amp:
            scores["B"] += 1.0  # rule R5

    # R6: B, 2*BSF, spectrum
    two_bsf = 2 * bsf
    two_bsf_idx = int(two_bsf / (fs / n))
    two_bsf_mag = xf_mag[two_bsf_idx]
    baseline_amp = baseline_amplitude(two_bsf, 0.04 * two_bsf)
    if baseline_amp > 0:
        if two_bsf_mag >= 2 * baseline_amp:
            scores["B"] += 0.6  # rule R6

    return scores
