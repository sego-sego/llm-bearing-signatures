import numpy as np
import scipy.signal as sig
import scipy.fft as fft
import scipy.stats as stats

def score_segment(x, fs, ff):
    # Preprocessing: Perform envelope analysis using high-frequency resonance technique
    analytic_signal = sig.hilbert(x)  # rule preprocessing
    envelope = np.abs(analytic_signal)

    # Preprocessing: Apply band-pass filtering based on spectral kurtosis
    f, Pxx = sig.welch(envelope, fs, nperseg=1024)
    kurtosis = stats.kurtosis(Pxx)  # Corrected to use scipy.stats.kurtosis
    f_kurtosis = f[np.argmax(kurtosis)]
    low, high = f_kurtosis - 0.5, f_kurtosis + 0.5

    # Ensure low and high are within valid range and greater than 0
    low = max(0.1, low)  # Ensure low is greater than 0
    high = max(0.1, high)  # Ensure high is greater than 0
    if low >= high:
        low = 0.1
        high = 0.2

    b, a = sig.butter(4, [low, high], btype='band', fs=fs)
    filtered_envelope = sig.filtfilt(b, a, envelope)  # rule preprocessing

    # Calculate FFT of the filtered envelope
    N = len(x)
    f_fft = fs * np.arange(N // 2 + 1) / N
    X_fft = fft.rfft(filtered_envelope)

    def harmonic_score(base_freq, harmonics, modulation_freq):
        score = 0
        base_bin = int(round(base_freq * N / fs))
        modulation_bin = int(round(modulation_freq * N / fs))
        tolerance_bin = int(round(0.02 * base_freq * N / fs))  # +-2% slip

        for k in harmonics:
            target_bin = k * base_bin
            for m in range(-2, 3):  # consider sidebands
                sideband_bin = target_bin + m * modulation_bin
                if 0 <= sideband_bin <= N // 2:
                    score += np.abs(X_fft[sideband_bin - tolerance_bin:sideband_bin + tolerance_bin + 1]).max()
        return score

    # Rule R1: Outer Race fault evidence score
    OR_score = harmonic_score(ff["BPFO"], [1, 2, 3], ff["fr"])  # rule R1

    # Rule R2: Inner Race fault evidence score
    IR_score = harmonic_score(ff["BPFI"], [1, 2, 3], ff["fr"])  # rule R2

    # Rule R3: Ball fault evidence score
    B_score = harmonic_score(ff["BSF"], [1, 2, 3], ff["FTF"])  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
