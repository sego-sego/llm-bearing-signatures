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
    # rule preprocessing: high-pass filter
    sos = signal.butter(10, 10, 'highpass', fs=fs, output='sos')
    x_filtered = signal.sosfilt(sos, x)
    # rule preprocessing: RMS value
    rms = np.sqrt(np.mean(x_filtered**2))
    # rule preprocessing: power spectrum
    xf = fft.fft(x_filtered)
    xf = fft.fftshift(xf)
    freqs = fft.fftshift(np.linspace(0, fs, N))
    power_spectrum = np.abs(xf)**2
    # rule preprocessing: envelope spectrum
    analytic_signal = signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft.fft(envelope))
    envelope_spectrum = fft.fftshift(envelope_spectrum)
    envelope_freqs = fft.fftshift(np.linspace(0, fs, N))

    # Helper function to get amplitude at a frequency, guarding against out-of-bounds
    def get_amplitude(freqs, spectrum, target_freq):
        bin_index = int(target_freq / (fs / N))
        if 0 <= bin_index < N:
            return spectrum[bin_index]
        else:
            return 0.0

    # rule R1: OR, BPFO, envelope_spectrum
    or_score = 0.0
    bpfo_1x = get_amplitude(envelope_freqs, envelope_spectrum, ff["BPFO"])
    bpfo_2x = get_amplitude(envelope_freqs, envelope_spectrum, 2 * ff["BPFO"])
    bpfo_3x = get_amplitude(envelope_freqs, envelope_spectrum, 3 * ff["BPFO"])
    avg_amplitude = np.mean(envelope_spectrum)  # Use mean instead of surrounding frequencies
    if avg_amplitude > 0:
        if bpfo_1x >= 3 * avg_amplitude:
            or_score += 1
        if bpfo_2x >= 3 * avg_amplitude:
            or_score += 1
        if bpfo_3x >= 3 * avg_amplitude:
            or_score += 1

    # rule R2: IR, BPFI, envelope_spectrum
    ir_score = 0.0
    bpfi_1x = get_amplitude(envelope_freqs, envelope_spectrum, ff["BPFI"])
    bpfi_2x = get_amplitude(envelope_freqs, envelope_spectrum, 2 * ff["BPFI"])
    bpfi_3x = get_amplitude(envelope_freqs, envelope_spectrum, 3 * ff["BPFI"])
    if avg_amplitude > 0:
        if bpfi_1x >= 3 * avg_amplitude:
            ir_score += 1
        if bpfi_2x >= 3 * avg_amplitude:
            ir_score += 1
        if bpfi_3x >= 3 * avg_amplitude:
            ir_score += 1

    # rule R3: B, BSF, envelope_spectrum
    b_score = 0.0
    bsf_1x = get_amplitude(envelope_freqs, envelope_spectrum, ff["BSF"])
    bsf_2x = get_amplitude(envelope_freqs, envelope_spectrum, 2 * ff["BSF"])
    bsf_3x = get_amplitude(envelope_freqs, envelope_spectrum, 3 * ff["BSF"])
    bsf_4x = get_amplitude(envelope_freqs, envelope_spectrum, 4 * ff["BSF"])
    if avg_amplitude > 0:
        if bsf_1x >= 3 * avg_amplitude:
            b_score += 1
        if bsf_2x >= 3 * avg_amplitude:
            b_score += 1
        if bsf_3x >= 3 * avg_amplitude:
            b_score += 1
        if bsf_4x >= 3 * avg_amplitude:
            b_score += 1

    # rule R4: OR, BPFO, spectrum
    fr_plus_bpfo = ff["fr"] + ff["BPFO"]
    fr_minus_bpfo = ff["fr"] - ff["BPFO"]
    sideband_amplitude_plus = get_amplitude(freqs, power_spectrum, fr_plus_bpfo)
    sideband_amplitude_minus = get_amplitude(freqs, power_spectrum, fr_minus_bpfo)
    noise_floor = np.mean(power_spectrum)
    if noise_floor > 0:
        if sideband_amplitude_plus >= 2 * noise_floor:
            or_score += 0.5
        if sideband_amplitude_minus >= 2 * noise_floor:
            or_score += 0.5

    # rule R5: IR, BPFI, spectrum
    fr_plus_bpfi = ff["fr"] + ff["BPFI"]
    fr_minus_bpfi = ff["fr"] - ff["BPFI"]
    sideband_amplitude_plus = get_amplitude(freqs, power_spectrum, fr_plus_bpfi)
    sideband_amplitude_minus = get_amplitude(freqs, power_spectrum, fr_minus_bpfi)
    if noise_floor > 0:
        if sideband_amplitude_plus >= 2 * noise_floor:
            ir_score += 0.5
        if sideband_amplitude_minus >= 2 * noise_floor:
            ir_score += 0.5

    return {"OR": or_score, "IR": ir_score, "B": b_score}
