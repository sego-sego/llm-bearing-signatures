import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate (not implemented as no speed variation data is provided)
    
    # rule preprocessing
    # Apply a bandpass filter centered on a high-frequency resonance
    f_low = 2 * ff["BPFO"]  # Assuming high-frequency resonance is around 2 * BPFO
    f_high = 3 * ff["BPFO"]  # Upper bound for the bandpass filter
    b, a = scipy.signal.butter(4, [f_low / (fs / 2), f_high / (fs / 2)], btype='band')
    x_filtered = scipy.signal.filtfilt(b, a, x)
    
    # rule preprocessing
    # Demodulate the filtered signal to obtain the envelope
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    
    # rule preprocessing
    # Calculate the power spectrum of the envelope
    n = len(envelope)
    f = scipy.fft.fftfreq(n, 1/fs)
    envelope_spectrum = np.abs(scipy.fft.fft(envelope))**2
    
    # rule R1
    bpfo_bin = int(round(ff["BPFO"] * n / fs))
    bpfo_peak = np.max(envelope_spectrum[max(0, bpfo_bin-1):min(n, bpfo_bin+2)])
    bpfo_baseline = np.mean(envelope_spectrum[max(0, bpfo_bin-10):min(n, bpfo_bin+11)])
    bpfo_score = bpfo_peak / (bpfo_baseline + 1e-10)  # Guard against zero division
    
    # rule R2
    bpfi_bin = int(round(ff["BPFI"] * n / fs))
    bpfi_peak = np.max(envelope_spectrum[max(0, bpfi_bin-1):min(n, bpfi_bin+2)])
    bpfi_baseline = np.mean(envelope_spectrum[max(0, bpfi_bin-10):min(n, bpfi_bin+11)])
    bpfi_score = bpfi_peak / (bpfi_baseline + 1e-10)  # Guard against zero division
    
    # rule R3
    bsf_bin = int(round(ff["BSF"] * n / fs))
    bsf_peak = np.max(envelope_spectrum[max(0, bsf_bin-1):min(n, bsf_bin+2)])
    bsf_baseline = np.mean(envelope_spectrum[max(0, bsf_bin-10):min(n, bsf_bin+11)])
    bsf_score = bsf_peak / (bsf_baseline + 1e-10)  # Guard against zero division
    
    # rule R4
    high_freq_band = envelope_spectrum[(f > 2 * ff["BPFO"]) & (f < 3 * ff["BPFO"])]
    kurtosis_value = scipy.stats.kurtosis(high_freq_band)
    kurtosis_baseline = 0  # Assuming baseline kurtosis is 0 for simplicity
    kurtosis_score = kurtosis_value / (kurtosis_baseline + 1e-10)  # Guard against zero division
    
    return {"OR": bpfo_score, "IR": bpfi_score, "B": bsf_score}
