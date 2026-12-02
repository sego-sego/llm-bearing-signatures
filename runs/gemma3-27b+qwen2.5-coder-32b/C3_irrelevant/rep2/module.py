import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing
    # High-pass filter to remove DC offset and low-frequency noise
    nyquist = 0.5 * fs
    cutoff = 5.0 / nyquist  # 5 Hz cutoff for high-pass filter
    b, a = butter(4, cutoff, btype='high', analog=False)
    x_filtered = filtfilt(b, a, x)

    # Calculate RMS value of the signal
    rms_value = np.sqrt(np.mean(x_filtered**2))

    # Compute the power spectrum
    n = len(x_filtered)
    freqs = rfftfreq(n, d=1/fs)
    spectrum = np.abs(rfft(x_filtered))

    # Compute the envelope spectrum
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(rfft(envelope))

    # Function to calculate the average amplitude of surrounding frequencies
    def avg_surrounding(spectrum, freqs, target_freq, tolerance):
        target_bin = np.argmin(np.abs(freqs - target_freq))
        lower_bin = max(0, target_bin - tolerance)
        upper_bin = min(len(freqs) - 1, target_bin + tolerance)
        surrounding = np.concatenate([spectrum[lower_bin:target_bin], spectrum[target_bin+1:upper_bin+1]])
        return np.mean(surrounding) if surrounding.size > 0 else 0.0

    # rule R1
    BPFO = ff["BPFO"]
    OR_score = 0.0
    for harmonic in [1, 2, 3]:
        BPFO_harmonic = harmonic * BPFO
        BPFO_harmonic_bin = np.argmin(np.abs(freqs - BPFO_harmonic))
        avg_amp = avg_surrounding(envelope_spectrum, freqs, BPFO_harmonic, int(0.02 * BPFO * n / fs))
        if avg_amp > 0:
            OR_score = max(OR_score, envelope_spectrum[BPFO_harmonic_bin] / avg_amp)

    # rule R2
    BPFI = ff["BPFI"]
    IR_score = 0.0
    for harmonic in [1, 2, 3]:
        BPFI_harmonic = harmonic * BPFI
        BPFI_harmonic_bin = np.argmin(np.abs(freqs - BPFI_harmonic))
        avg_amp = avg_surrounding(envelope_spectrum, freqs, BPFI_harmonic, int(0.02 * BPFI * n / fs))
        if avg_amp > 0:
            IR_score = max(IR_score, envelope_spectrum[BPFI_harmonic_bin] / avg_amp)

    # rule R3
    BSF = ff["BSF"]
    B_score = 0.0
    for harmonic in [1, 2, 3, 4]:
        BSF_harmonic = harmonic * BSF
        BSF_harmonic_bin = np.argmin(np.abs(freqs - BSF_harmonic))
        avg_amp = avg_surrounding(envelope_spectrum, freqs, BSF_harmonic, int(0.02 * BSF * n / fs))
        if avg_amp > 0:
            B_score = max(B_score, envelope_spectrum[BSF_harmonic_bin] / avg_amp)

    # rule R4
    fr = ff["fr"]
    noise_floor = np.mean(spectrum[:int(0.1 * fs / nyquist * n)])
    for harmonic in [1, 2, 3]:
        BPFO_harmonic = harmonic * BPFO
        sideband_pos = fr + BPFO_harmonic
        sideband_neg = fr - BPFO_harmonic
        sideband_pos_bin = np.argmin(np.abs(freqs - sideband_pos))
        sideband_neg_bin = np.argmin(np.abs(freqs - sideband_neg))
        if noise_floor > 0:
            OR_score += spectrum[sideband_pos_bin] / noise_floor if sideband_pos_bin < len(freqs) else 0.0
            OR_score += spectrum[sideband_neg_bin] / noise_floor if sideband_neg_bin < len(freqs) else 0.0

    # rule R5
    for harmonic in [1, 2, 3]:
        BPFI_harmonic = harmonic * BPFI
        sideband_pos = fr + BPFI_harmonic
        sideband_neg = fr - BPFI_harmonic
        sideband_pos_bin = np.argmin(np.abs(freqs - sideband_pos))
        sideband_neg_bin = np.argmin(np.abs(freqs - sideband_neg))
        if noise_floor > 0:
            IR_score += spectrum[sideband_pos_bin] / noise_floor if sideband_pos_bin < len(freqs) else 0.0
            IR_score += spectrum[sideband_neg_bin] / noise_floor if sideband_neg_bin < len(freqs) else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
