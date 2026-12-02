import numpy as np
from scipy.signal import hilbert
from scipy.fft import fft, ifft, fftshift, ifftshift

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
    # Preprocessing
    # rule preprocessing step 1: Demodulate the accelerometer signal
    analytic_signal = hilbert(x)
    demodulated_signal = np.abs(analytic_signal)
    
    # rule preprocessing step 2: Calculate the envelope spectrum
    N = len(x)
    envelope_spectrum = np.abs(fftshift(fft(demodulated_signal)))
    freqs = np.linspace(-fs/2, fs/2, N)
    
    # rule preprocessing step 3: Normalize the amplitude of the envelope spectrum
    envelope_spectrum /= np.max(envelope_spectrum)
    
    def calculate_score(base_freq, modulation_freq, harmonics, threshold, tolerance):
        base_index = np.argmin(np.abs(freqs - base_freq))
        score = 0
        for h in range(1, harmonics + 1):
            target_freq = h * base_freq
            target_index = np.argmin(np.abs(freqs - target_freq))
            sideband_indices = [
                np.argmin(np.abs(freqs - (target_freq + k * modulation_freq)))
                for k in range(-1, 2)
            ]
            sideband_amplitudes = envelope_spectrum[sideband_indices]
            mean_sideband = np.mean(sideband_amplitudes)
            std_sideband = np.std(sideband_amplitudes)
            if std_sideband > 0:
                score += np.max(sideband_amplitudes) / std_sideband
        return score * threshold
    
    # rule R1: Outer Race Fault
    OR_score = calculate_score(ff["BPFO"], ff["fr"], 5, 3, 0.02)  # rule R1
    
    # rule R2: Inner Race Fault
    IR_score = calculate_score(ff["BPFI"], ff["fr"], 5, 3, 0.02)  # rule R2
    
    # rule R3: Ball Fault
    B_score = calculate_score(ff["BSF"], ff["FTF"], 2, 2.5, 0.02)  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
