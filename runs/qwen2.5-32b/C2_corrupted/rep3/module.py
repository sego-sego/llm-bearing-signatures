import numpy as np
from scipy.signal import hilbert, butter, filtfilt
from scipy.stats import kurtosis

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
    x = np.array(x, dtype=np.float64)
    fs = float(fs)
    fr = float(ff["fr"])
    FTF = float(ff["FTF"])
    BPFO = float(ff["BPFO"])
    BPFI = float(ff["BPFI"])
    BSF = float(ff["BSF"])
    
    # Step 1: Band-pass filtering using spectral kurtosis
    frequencies, kurt = spectral_kurtosis(x, fs)
    band = find_kurtosis_band(frequencies, kurt)
    if band[0] <= 0:
        band[0] = 1e-9
    if band[1] <= 0:
        band[1] = 1e-9
    if band[0] >= band[1]:
        band[0], band[1] = band[1], band[0]
    b, a = butter_bandpass(band[0], band[1], fs)
    x_filtered = filtfilt(b, a, x)
    
    # Step 2: Generate envelope spectrum using Hilbert transform
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_fft = np.abs(np.fft.fft(envelope))
    envelope_frequencies = np.fft.fftfreq(len(envelope_fft), 1/fs)
    
    # Rule R1: Outer Race Fault
    OR_score = harmonic_score(envelope_fft, envelope_frequencies, BPFO, fr, 10, 0.02) # rule R1
    
    # Rule R2: Inner Race Fault
    IR_score = harmonic_score(envelope_fft, envelope_frequencies, BPFI, fr, 10, 0.02) # rule R2
    
    # Rule R3: Ball Fault
    B_score = harmonic_score(envelope_fft, envelope_frequencies, BSF, FTF, 10, 0.02) # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

def harmonic_score(fft, freqs, base_freq, mod_freq, factor, tol):
    scores = []
    for k in range(1, 4):
        base_freq_k = k * base_freq
        idx = np.where((freqs >= base_freq_k * (1 - tol)) & (freqs <= base_freq_k * (1 + tol)))[0]
        if len(idx) > 0:
            max_amp = np.max(fft[idx])
            baseline = np.mean(fft[np.where(freqs < base_freq_k * 0.5)[0]])
            scores.append(max_amp / (baseline + 1e-9))
    return np.max(scores) if scores else 0

def spectral_kurtosis(x, fs):
    f, Pxx = np.fft.fftfreq(len(x), 1/fs), np.abs(np.fft.fft(x))**2
    return f, kurtosis(Pxx)

def find_kurtosis_band(frequencies, kurtosis_values):
    max_kurtosis_idx = np.argmax(kurtosis_values)
    band_center = frequencies[max_kurtosis_idx]
    band_width = 0.1 * frequencies[-1]  # 10% of the Nyquist frequency
    return [band_center - band_width / 2, band_center + band_width / 2]

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a
