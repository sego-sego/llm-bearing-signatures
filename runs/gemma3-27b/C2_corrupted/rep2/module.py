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
    # rule preprocessing: Demodulate the accelerometer signal
    analytic_signal = signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    # rule preprocessing: Calculate the envelope spectrum.
    N = n  # Use the full length for the envelope spectrum
    yf = fft.fft(envelope, N)
    xf = fft.fftfreq(N, 1 / fs)
    xf = fft.fftshift(xf)
    yf = fft.fftshift(yf)
    # rule preprocessing: Normalize the amplitude of the envelope spectrum.
    envelope_spectrum = np.abs(yf) / n

    # Calculate baseline noise level (median of the spectrum, excluding frequencies near known faults)
    fault_freqs = [ff["BPFO"], ff["BPFI"], ff["BSF"], ff["FTF"], ff["fr"]]
    baseline_indices = []
    for i, f in enumerate(xf):
        is_fault = False
        for fault_freq in fault_freqs:
            if abs(f - fault_freq) <= 0.1 * fault_freq:  # Tolerance for fault frequencies
                is_fault = True
                break
        if not is_fault:
            baseline_indices.append(i)
    baseline_amplitudes = envelope_spectrum[baseline_indices]
    baseline_std = np.std(baseline_amplitudes)
    baseline_mean = np.mean(baseline_amplitudes)

    # rule R1: OR
    bpfo = ff["BPFO"]
    bpfo_bin = int(round(bpfo / (fs / n)))  # Convert Hz to bin index
    bpfo_bin = np.clip(bpfo_bin, 0, n // 2)  # Keep index within bounds
    or_score = 0.0
    for h in range(1, 6):  # Harmonics up to 5th
        harmonic_freq = h * bpfo
        harmonic_bin = int(round(harmonic_freq / (fs / n)))
        harmonic_bin = np.clip(harmonic_bin, 0, n // 2)
        amplitude = envelope_spectrum[harmonic_bin]
        if amplitude > baseline_mean + 3 * baseline_std:
            or_score += 1.0

    # rule R2: IR
    bpfi = ff["BPFI"]
    bpfi_bin = int(round(bpfi / (fs / n)))  # Convert Hz to bin index
    bpfi_bin = np.clip(bpfi_bin, 0, n // 2)  # Keep index within bounds
    ir_score = 0.0
    for h in range(1, 6):  # Harmonics up to 5th
        harmonic_freq = h * bpfi
        harmonic_bin = int(round(harmonic_freq / (fs / n)))
        harmonic_bin = np.clip(harmonic_bin, 0, n // 2)
        amplitude = envelope_spectrum[harmonic_bin]
        if amplitude > baseline_mean + 3 * baseline_std:
            ir_score += 1.0

    # rule R3: B
    bsf = ff["BSF"]
    bsf_bin = int(round(bsf / (fs / n)))  # Convert Hz to bin index
    bsf_bin = np.clip(bsf_bin, 0, n // 2)  # Keep index within bounds
    b_score = 0.0
    for freq in [bsf, 2 * bsf]:
        freq_bin = int(round(freq / (fs / n)))
        freq_bin = np.clip(freq_bin, 0, n // 2)
        amplitude = envelope_spectrum[freq_bin]
        if amplitude > baseline_mean + 2.5 * baseline_std:
            b_score += 1.0

    return {"OR": or_score, "IR": ir_score, "B": b_score}
