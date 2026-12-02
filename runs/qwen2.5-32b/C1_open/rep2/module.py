import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, fftfreq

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
    # Preprocessing step: Apply high-frequency resonance band-pass filtering
    def band_pass_filter(x, fs, lowcut, highcut):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(5, [low, high], btype='band')
        y = filtfilt(b, a, x)
        return y
    
    # Preprocessing step: Perform envelope detection using high-frequency carrier signal
    def envelope_detection(x):
        analytic_signal = hilbert(x)
        amplitude_envelope = np.abs(analytic_signal)
        return amplitude_envelope
    
    # Preprocessing step: Calculate bispectrum for non-linear phase coupling analysis
    def bispectrum(x):
        N = len(x)
        X = fft(x)
        f = fftfreq(N, 1/fs)[:N//2]
        bispec = np.zeros((N//2, N//2), dtype=complex)
        for u in range(N//2):
            for v in range(N//2):
                bispec[u, v] = X[u] * X[v] * np.conj(X[u+v])
        return bispec, f
    
    # High-pass filter to reduce shaft and gear mesh signals
    x_filtered = band_pass_filter(x, fs, 50, 1000)  # Assuming 50Hz to 1000Hz band-pass
    
    # Extract the envelope spectrum
    envelope = envelope_detection(x_filtered)
    
    # Perform FFT on the envelope to get the envelope spectrum
    N = len(envelope)
    envelope_fft = fft(envelope)[:N//2]
    freqs = fftfreq(N, 1/fs)[:N//2]
    
    # Rule implementation
    def score_fault(f_base, harmonics, modulation_freq, envelope_fft, freqs):
        score = 0.0
        for k in harmonics:
            f_target = k * f_base
            idx = np.argmin(np.abs(freqs - f_target))
            if idx < len(envelope_fft):
                score += envelope_fft[idx].real
        # Check for modulation sidebands
        if modulation_freq > 0:
            for k in harmonics:
                f_target = k * f_base
                idx = np.argmin(np.abs(freqs - f_target))
                for sideband in [-modulation_freq, modulation_freq]:
                    f_sideband = f_target + sideband
                    idx_sideband = np.argmin(np.abs(freqs - f_sideband))
                    if idx_sideband < len(envelope_fft):
                        score += envelope_fft[idx_sideband].real
        return max(score, 0.0)
    
    # Rule R1: Outer race fault
    score_OR = score_fault(ff["BPFO"], [1, 2, 3], ff["fr"], envelope_fft, freqs)  # rule R1
    
    # Rule R2: Inner race fault
    score_IR = score_fault(ff["BPFI"], [1, 2, 3], ff["fr"], envelope_fft, freqs)  # rule R2
    
    # Rule R3: Ball fault
    score_B = score_fault(2 * ff["BSF"], [1, 2, 3], ff["FTF"], envelope_fft, freqs)  # rule R3
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}

