import numpy as np
from scipy.signal import hilbert
from scipy.fft import fft, ifft, fftfreq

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
    freq_resolution = fs / N
    freqs = fftfreq(N, 1/fs)
    
    # Rule "preprocessing": Generate the envelope spectrum using the Hilbert transform
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_fft = np.abs(fft(envelope))
    
    # Rule "preprocessing": Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    modulated_signal = envelope * np.cos(2 * np.pi * freqs[0] * np.arange(N) / fs)
    modulated_fft = np.abs(fft(modulated_signal))
    
    # Rule R1: Check for outer race fault
    or_score = check_fault(modulated_fft, freqs, ff["BPFO"], ff["fr"], 3, 2, 0.02)  # rule R1
    
    # Rule R2: Check for inner race fault
    ir_score = check_fault(modulated_fft, freqs, ff["BPFI"], ff["fr"], 3, 2, 0.02)  # rule R2
    
    # Rule R3: Check for ball fault
    b_score = check_fault(modulated_fft, freqs, ff["BSF"], ff["FTF"], 3, 2, 0.02)  # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

def check_fault(fft_data, freqs, base_freq, mod_freq, num_harmonics, amplitude_multiplier, tolerance):
    """
    Checks for fault evidence in the FFT data.
    """
    base_bin = int(base_freq / (freqs[1] - freqs[0]))
    mod_bin = int(mod_freq / (freqs[1] - freqs[0]))
    baseline = np.mean(fft_data)
    score = 0.0
    
    for k in range(1, num_harmonics + 1):
        harmonic_bin = int(k * base_bin)
        lower_sideband_bin = harmonic_bin - mod_bin
        upper_sideband_bin = harmonic_bin + mod_bin
        lower_sideband_bin = max(0, min(len(fft_data) - 1, lower_sideband_bin))
        upper_sideband_bin = max(0, min(len(fft_data) - 1, upper_sideband_bin))
        
        harmonic_amp = fft_data[harmonic_bin]
        lower_sideband_amp = fft_data[lower_sideband_bin]
        upper_sideband_amp = fft_data[upper_sideband_bin]
        
        harmonic_score = harmonic_amp - amplitude_multiplier * baseline
        sideband_score = (lower_sideband_amp + upper_sideband_amp) / 2 - amplitude_multiplier * baseline
        
        score += harmonic_score + sideband_score
    
    return score
