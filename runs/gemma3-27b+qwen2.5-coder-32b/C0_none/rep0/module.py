import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq, irfft

def score_segment(x, fs, ff):
    # rule preprocessing
    nyquist = 0.5 * fs
    cutoff = 0.1 * nyquist  # arbitrary low-pass cutoff
    b, a = butter(4, cutoff / nyquist, btype='low')
    x_filtered = filtfilt(b, a, x)  # rule Filter signal

    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)  # rule Compute envelope spectrum

    fft_spectrum = rfft(x_filtered)
    freqs = rfftfreq(len(x_filtered), 1/fs)  # rule Compute FFT spectrum

    cepstrum = np.abs(rfft(np.log(np.abs(fft_spectrum))))  # rule Compute cepstrum

    def harmonic_score(freq, spectrum, domain_freqs, tolerance=0.02):
        target_indices = np.where((domain_freqs >= (1 - tolerance) * freq) & (domain_freqs <= (1 + tolerance) * freq))[0]
        target_amplitude = np.sum(spectrum[target_indices])
        baseline_indices = np.where((domain_freqs >= 0.8 * freq) & (domain_freqs <= 1.2 * freq))[0]
        baseline_amplitude = np.mean(spectrum[baseline_indices])
        return target_amplitude / baseline_amplitude if baseline_amplitude > 0 else 0

    def sideband_score(freq, base_freq, spectrum, domain_freqs, tolerance=0.02):
        sideband1_freq = base_freq + freq
        sideband2_freq = base_freq - freq
        sideband1_indices = np.where((domain_freqs >= (1 - tolerance) * sideband1_freq) & (domain_freqs <= (1 + tolerance) * sideband1_freq))[0]
        sideband2_indices = np.where((domain_freqs >= (1 - tolerance) * sideband2_freq) & (domain_freqs <= (1 + tolerance) * sideband2_freq))[0]
        sideband1_amplitude = np.sum(spectrum[sideband1_indices])
        sideband2_amplitude = np.sum(spectrum[sideband2_indices])
        baseline_indices = np.where((domain_freqs >= 0.8 * base_freq) & (domain_freqs <= 1.2 * base_freq))[0]
        baseline_amplitude = np.mean(spectrum[baseline_indices])
        return (sideband1_amplitude + sideband2_amplitude) / baseline_amplitude if baseline_amplitude > 0 else 0

    # rule R1
    OR_score_env = harmonic_score(ff["BPFO"], rfft(envelope), freqs) * 3

    # rule R2
    OR_score_fft = sideband_score(ff["BPFO"], ff["fr"], fft_spectrum, freqs) * 2

    # rule R3
    IR_score_env = harmonic_score(ff["BPFI"], rfft(envelope), freqs) * 3

    # rule R4
    IR_score_fft = sideband_score(ff["BPFI"], ff["fr"], fft_spectrum, freqs) * 2

    # rule R5
    B_score_env = harmonic_score(ff["BSF"], rfft(envelope), freqs) * 3

    # rule R6
    B_score_fft = harmonic_score(2 * ff["BSF"], fft_spectrum, freqs) * 2

    return {"OR": max(OR_score_env, OR_score_fft), "IR": max(IR_score_env, IR_score_fft), "B": max(B_score_env, B_score_fft)}
