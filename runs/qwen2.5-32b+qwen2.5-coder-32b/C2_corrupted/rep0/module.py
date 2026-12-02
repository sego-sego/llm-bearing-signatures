import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, ifft, fftshift, ifftshift

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulation step skipped as no carrier frequency is provided; assuming raw signal is already demodulated
    # Apply a band-pass filter to isolate the bearing characteristic frequencies
    nyquist = 0.5 * fs
    low = min(ff.values()) - 5  # 5 Hz below the lowest characteristic frequency
    high = max(ff.values()) + 5  # 5 Hz above the highest characteristic frequency
    b, a = butter(4, [low / nyquist, high / nyquist], btype='band')
    x_filtered = filtfilt(b, a, x)  # rule preprocessing
    
    # Calculate the envelope spectrum using the Hilbert transform
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_fft = fft(envelope)
    freqs = np.fft.fftfreq(len(envelope), d=1/fs)  # rule preprocessing
    
    def harmonic_energy(base_freq, harmonics, tolerance):
        base_bin = int(round(base_freq * len(envelope) / fs))
        total_energy = 0
        for k in harmonics:
            for tol in np.linspace(-tolerance, tolerance, 101):  # rule tolerance
                freq_target = k * base_freq * (1 + tol)
                bin_target = int(round(freq_target * len(envelope) / fs))
                if 0 <= bin_target < len(envelope):
                    total_energy += np.abs(envelope_fft[bin_target]) ** 2  # rule evidence
        return total_energy
    
    def sideband_energy(base_freq, modulating_freqs, harmonics, tolerance):
        base_bin = int(round(base_freq * len(envelope) / fs))
        total_energy = 0
        for k in harmonics:
            for mod_freq in modulating_freqs:
                for tol in np.linspace(-tolerance, tolerance, 101):  # rule tolerance
                    freq_target = k * base_freq * (1 + tol) + mod_freq
                    bin_target = int(round(freq_target * len(envelope) / fs))
                    if 0 <= bin_target < len(envelope):
                        total_energy += np.abs(envelope_fft[bin_target]) ** 2  # rule evidence
                    freq_target = k * base_freq * (1 + tol) - mod_freq
                    bin_target = int(round(freq_target * len(envelope) / fs))
                    if 0 <= bin_target < len(envelope):
                        total_energy += np.abs(envelope_fft[bin_target]) ** 2  # rule evidence
        return total_energy
    
    # Calculate fault evidence scores
    OR_energy = sideband_energy(ff["BPFO"], [ff["fr"], ff["FTF"]], [1, 2, 3], 0.02)  # rule R1
    IR_energy = sideband_energy(ff["BPFI"], [ff["fr"]], [1, 2, 3], 0.02)  # rule R2
    B_energy = sideband_energy(ff["BSF"], [ff["FTF"]], [1, 2, 3], 0.02)  # rule R3
    
    # Placeholder for baseline energy calculation; in practice, compare against healthy baseline
    baseline_energy = 1.0  # This should be replaced with actual baseline energy
    
    # Calculate scores relative to baseline
    OR_score = OR_energy / (baseline_energy * 12)  # rule condition
    IR_score = IR_energy / (baseline_energy * 12)  # rule condition
    B_score = B_energy / (baseline_energy * 12)  # rule condition
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
