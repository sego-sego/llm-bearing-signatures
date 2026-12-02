import numpy as np
import scipy.signal as signal

def score_segment(x, fs, ff):
    # rule preprocessing
    # High-pass filter to remove low-frequency noise and DC offset
    nyquist = 0.5 * fs
    b, a = signal.butter(4, 1 / nyquist, btype='high', analog=False)
    x_hp = signal.filtfilt(b, a, x)
    
    # Demodulate the signal using bandpass filters centered at hypothesized resonant frequencies
    def demodulate(signal, freq):
        low = (freq - 2 * ff['fr']) / nyquist
        high = (freq + 2 * ff['fr']) / nyquist
        b, a = signal.butter(4, [low, high], btype='bandpass', analog=False)
        demodulated = signal.filtfilt(b, a, signal)
        envelope = np.abs(signal.hilbert(demodulated))
        return envelope
    
    # Calculate the power spectrum of the demodulated signal
    def envelope_spectrum(envelope):
        n = len(envelope)
        f = np.fft.rfftfreq(n, 1 / fs)
        spectrum = np.abs(np.fft.rfft(envelope)) ** 2
        return f, spectrum
    
    # Calculate the RMS value of the demodulated signal
    def rms(signal):
        return np.sqrt(np.mean(signal ** 2))
    
    # Rule implementation
    def check_fault(freq, spectrum, f, rms_value, tolerance=0.02, harmonic_count=3):
        score = 0
        for h in range(1, harmonic_count + 1):
            target_freq = h * freq
            target_idx = np.argmin(np.abs(f - target_freq))
            actual_freq = f[target_idx]
            if np.abs(actual_freq - target_freq) / target_freq < tolerance:
                peak_value = spectrum[target_idx]
                if peak_value >= 3 * rms_value:
                    score += peak_value
        return score
    
    # Demodulate and analyze for outer race fault (OR)
    envelope_or = demodulate(x_hp, ff['BPFO'])
    f_or, spectrum_or = envelope_spectrum(envelope_or)
    rms_or = rms(envelope_or)
    score_or = check_fault(ff['BPFO'], spectrum_or, f_or, rms_or)
    
    # Demodulate and analyze for inner race fault (IR)
    envelope_ir = demodulate(x_hp, ff['BPFI'])
    f_ir, spectrum_ir = envelope_spectrum(envelope_ir)
    rms_ir = rms(envelope_ir)
    score_ir = check_fault(ff['BPFI'], spectrum_ir, f_ir, rms_ir)
    
    # Demodulate and analyze for ball fault (B)
    envelope_b = demodulate(x_hp, ff['BSF'])
    f_b, spectrum_b = envelope_spectrum(envelope_b)
    rms_b = rms(envelope_b)
    score_b = check_fault(ff['BSF'], spectrum_b, f_b, rms_b, tolerance=0.02, harmonic_count=3)
    
    # Rule R4: Increased RMS value of the demodulated signal
    rms_total = rms(x_hp)
    if rms_total >= 2 * rms(x):
        score_or += rms_total
        score_ir += rms_total
        score_b += rms_total
    
    return {"OR": score_or, "IR": score_ir, "B": score_b}
