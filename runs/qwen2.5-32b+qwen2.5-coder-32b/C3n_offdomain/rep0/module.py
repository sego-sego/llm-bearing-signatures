import numpy as np
from scipy.signal import hilbert
from scipy.fft import fft, fftfreq

def score_segment(x, fs, ff):
    # rule preprocessing
    # Filter signal to remove noise and irrelevant frequencies
    # Standard bandpass filter to remove low-frequency noise and high-frequency noise
    nyquist = 0.5 * fs
    lowcut = 10 / nyquist
    highcut = 1000 / nyquist
    b, a = np.array([0.00076607, 0.0022982, 0.0022982, 0.00076607]), np.array([1., -1.89685478, 0.90065836])
    x_filtered = np.convolve(x, b, mode='same')
    x_filtered = np.convolve(x_filtered, a, mode='same')
    
    # Compute the envelope spectrum
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_fft = fft(envelope)
    envelope_fft = np.abs(envelope_fft[:len(envelope)//2])
    freqs = fftfreq(len(envelope), 1/fs)[:len(envelope)//2]
    
    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    tolerance = 0.02 * BPFO
    OR_score = 0
    for k in range(1, 4):
        target_freq = k * BPFO
        indices = np.where((freqs >= target_freq - tolerance) & (freqs <= target_freq + tolerance))
        OR_score += np.max(envelope_fft[indices])
        # rule R1 sidebands
        for sideband in [-1, 1]:
            sideband_freq = target_freq + sideband * fr
            indices = np.where((freqs >= sideband_freq - tolerance) & (freqs <= sideband_freq + tolerance))
            OR_score += np.max(envelope_fft[indices])
    
    # rule R2
    BPFI = ff["BPFI"]
    IR_score = 0
    for k in range(1, 4):
        target_freq = k * BPFI
        indices = np.where((freqs >= target_freq - tolerance) & (freqs <= target_freq + tolerance))
        IR_score += np.max(envelope_fft[indices])
        # rule R2 sidebands
        for sideband in [-1, 1]:
            sideband_freq = target_freq + sideband * fr
            indices = np.where((freqs >= sideband_freq - tolerance) & (freqs <= sideband_freq + tolerance))
            IR_score += np.max(envelope_fft[indices])
    
    # rule R3
    BSF = ff["BSF"]
    B_score = 0
    for k in range(1, 4):
        target_freq = k * BSF
        indices = np.where((freqs >= target_freq - tolerance) & (freqs <= target_freq + tolerance))
        B_score += np.max(envelope_fft[indices])
        # rule R3 sidebands
        for sideband in [-1, 1]:
            sideband_freq = target_freq + sideband * fr
            indices = np.where((freqs >= sideband_freq - tolerance) & (freqs <= sideband_freq + tolerance))
            B_score += np.max(envelope_fft[indices])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
