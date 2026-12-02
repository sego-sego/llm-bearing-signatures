import numpy as np
import scipy.signal as signal

def score_segment(x, fs, ff):
    # Preprocessing: Bandpass filtering around the base frequencies
    nyquist = 0.5 * fs
    b, a = signal.butter(4, [0.1 / nyquist, 2000 / nyquist], btype='band')
    x_filtered = signal.filtfilt(b, a, x)  # rule preprocessing

    # Preprocessing: Compute the envelope spectrum
    analytic_signal = signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(np.fft.fft(envelope))**2 / len(envelope)
    freqs = np.fft.fftfreq(len(envelope), 1/fs)  # rule preprocessing

    # Preprocessing: Compute the power spectrum
    power_spectrum = np.abs(np.fft.fft(x_filtered))**2 / len(x_filtered)  # rule preprocessing

    def compute_score(base_freq, modulation_freq, tolerance):
        base_index = int(round(base_freq / (fs / len(x))))
        modulation_index = int(round(modulation_freq / (fs / len(x))))
        score = 0.0
        for n in range(1, 6):  # consider up to 5 harmonics
            base_harmonic_index = base_index * n
            if base_harmonic_index < len(envelope_spectrum):
                harmonic_energy = envelope_spectrum[base_harmonic_index]
                sidebands = [
                    base_harmonic_index + k * modulation_index for k in range(-5, 6)
                    if 0 <= base_harmonic_index + k * modulation_index < len(envelope_spectrum)
                ]
                sideband_energy = np.sum(envelope_spectrum[sidebands])
                if harmonic_energy > 0:
                    score += sideband_energy / harmonic_energy  # rule evidence, rule modulation
        return score

    OR_score = compute_score(ff["BPFO"], ff["fr"], 0.02)  # rule R1
    IR_score = compute_score(ff["BPFI"], ff["fr"], 0.02)  # rule R2
    B_score = compute_score(ff["BSF"], ff["FTF"], 0.02)   # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
