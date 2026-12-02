import numpy as np
from scipy.signal import butter, lfilter, hilbert
from scipy.fft import fft, ifft
from scipy.stats import kurtosis

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if low >= 1 or high >= 1:
        return np.zeros_like(data)
    b, a = butter(order, [low, high], btype='band')
    y = lfilter(b, a, data)
    return y

def envelope_spectrum(x, fs):
    analytic_signal = hilbert(x)
    amplitude_envelope = np.abs(analytic_signal)
    return fft(amplitude_envelope)

def cepstrum(x):
    spectrum = fft(x)
    log_spectrum = np.log(np.abs(spectrum))
    cepstrum = ifft(log_spectrum)
    return cepstrum

def score_segment(x, fs, ff):
    results = {"OR": 0.0, "IR": 0.0, "B": 0.0}
    
    # Rule R1: OR fault evidence in envelope spectrum
    envelope = envelope_spectrum(x, fs)
    for k in range(1, 4):
        freq_index = int(ff["BPFO"] * k * len(x) / fs)
        if freq_index < len(envelope):
            sideband_indices = [int(freq_index + ff["fr"] * len(x) / fs),
                                int(freq_index - ff["fr"] * len(x) / fs)]
            sideband_indices = [i for i in sideband_indices if 0 <= i < len(envelope)]
            if sideband_indices:
                sideband_energy = np.mean(np.abs(envelope[sideband_indices]))
                harmonic_energy = np.abs(envelope[freq_index])
                results["OR"] += harmonic_energy / (sideband_energy + 1e-10)  # rule R1
                results["OR"] = max(0.0, min(1.0, results["OR"]))  # clamp to [0, 1]
    
    # Rule R2: IR fault evidence in spectrum
    spectrum = fft(x)
    for k in range(1, 4):
        freq_index = int(ff["BPFI"] * k * len(x) / fs)
        if freq_index < len(spectrum):
            sideband_indices = [int(freq_index + ff["fr"] * len(x) / fs),
                                int(freq_index - ff["fr"] * len(x) / fs)]
            sideband_indices = [i for i in sideband_indices if 0 <= i < len(spectrum)]
            if sideband_indices:
                sideband_energy = np.mean(np.abs(spectrum[sideband_indices]))
                harmonic_energy = np.abs(spectrum[freq_index])
                results["IR"] += harmonic_energy / (sideband_energy + 1e-10)  # rule R2
                results["IR"] = max(0.0, min(1.0, results["IR"]))  # clamp to [0, 1]
    
    # Rule R3: B fault evidence in cepstrum
    cepstrum_result = cepstrum(x)
    kurtosis_value = kurtosis(cepstrum_result)
    base_index = int(ff["BSF"] * len(x) / fs)
    sideband_indices = [int(base_index + ff["FTF"] * len(x) / fs),
                        int(base_index - ff["FTF"] * len(x) / fs)]
    sideband_indices = [i for i in sideband_indices if 0 <= i < len(cepstrum_result)]
    if sideband_indices:
        sideband_kurtosis = kurtosis(cepstrum_result[sideband_indices])
        results["B"] += kurtosis_value / (sideband_kurtosis + 1e-10)  # rule R3
        results["B"] = max(0.0, min(1.0, results["B"]))  # clamp to [0, 1]
    
    # Rule R4 and R5: Amplitude modulation of 28 KHz signal in time domain
    if fs >= 28500 * 2:
        high_freq_signal = bandpass_filter(x, 27500, 28500, fs, order=5)
        analytic_signal = hilbert(high_freq_signal)
        amplitude_envelope = np.abs(analytic_signal)
        spectrum = fft(amplitude_envelope)
        for fault, base_freq in [("OR", ff["BPFI"]), ("IR", ff["BPFO"])]:
            sideband_indices = [int(base_freq * len(x) / fs),
                                int(-base_freq * len(x) / fs)]
            sideband_indices = [i for i in sideband_indices if 0 <= i < len(spectrum)]
            if sideband_indices:
                sideband_energy = np.mean(np.abs(spectrum[sideband_indices]))
                harmonic_energy = np.abs(spectrum[0])
                results[fault] += harmonic_energy / (sideband_energy + 1e-10)  # rules R4, R5
                results[fault] = max(0.0, min(1.0, results[fault]))  # clamp to [0, 1]
    
    return results
