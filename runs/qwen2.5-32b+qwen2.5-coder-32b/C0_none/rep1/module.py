import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # rule preprocessing
    nyquist = fs / 2
    freqs = np.array([ff["fr"], ff["FTF"], ff["BPFO"], ff["BPFI"], ff["BSF"]])
    low = max(0.1, np.min(freqs) - 2 * np.std(freqs))
    high = min(nyquist - 0.1, np.max(freqs) + 2 * np.std(freqs))
    sos = scipy.signal.butter(4, [low, high], btype='band', fs=fs, output='sos')
    x_filtered = scipy.signal.sosfilt(sos, x)
    
    # rule envelope detection
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    
    # rule R1
    n = len(x)
    freq_res = fs / n
    bpfo_bin = round(ff["BPFO"] / freq_res)
    fr_bin = round(ff["fr"] / freq_res)
    envelope_fft = np.abs(scipy.fft.fft(envelope))**2
    harmonics_r1 = [bpfo_bin * k for k in range(1, 4) if bpfo_bin * k < n // 2]
    sidebands_r1 = [h + fr_bin * m for h in harmonics_r1 for m in range(-1, 2)]
    sidebands_r1 = [s for s in sidebands_r1 if 0 <= s < n // 2]
    r1_score = np.sum(envelope_fft[sidebands_r1]) / (len(sidebands_r1) if sidebands_r1 else 1)
    
    # rule R2
    bpfi_bin = round(ff["BPFI"] / freq_res)
    harmonics_r2 = [bpfi_bin * k for k in range(1, 4) if bpfi_bin * k < n // 2]
    sidebands_r2 = [h + fr_bin * m for h in harmonics_r2 for m in range(-1, 2)]
    sidebands_r2 = [s for s in sidebands_r2 if 0 <= s < n // 2]
    r2_score = np.sum(envelope_fft[sidebands_r2]) / (len(sidebands_r2) if sidebands_r2 else 1)
    
    # rule R3
    bsf_bin = round(ff["BSF"] / freq_res)
    harmonics_r3 = [bsf_bin * k for k in range(1, 4) if bsf_bin * k < n // 2]
    spectrum = np.abs(scipy.fft.fft(x_filtered))**2
    r3_score = np.sum(spectrum[harmonics_r3]) / (len(harmonics_r3) if harmonics_r3 else 1)
    
    # rule R4
    cepstrum = np.abs(scipy.fft.ifft(np.log(spectrum + 1e-10)))
    bsf_double_bin = round(2 * ff["BSF"] / freq_res)
    r4_score = cepstrum[bsf_double_bin] if 0 <= bsf_double_bin < n // 2 else 0
    
    return {"OR": r1_score, "IR": r2_score, "B": r3_score + r4_score}
