import numpy as np
from scipy.signal import hilbert, butter, filtfilt
from scipy.fft import rfft, rfftfreq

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
    # rule preprocessing
    b, a = butter(4, 0.5, btype='low', fs=fs)  # Low-pass filter at 0.5*fs Hz
    x_filtered = filtfilt(b, a, x)  # Apply the filter
    
    # Compute envelope spectrum
    # rule preprocessing
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = rfft(envelope)
    freqs = rfftfreq(len(x), 1/fs)
    
    # Base function to compute score for given rule
    def compute_score(base_freq, harmonics, domain, tolerance, threshold):
        score = 0
        if domain == "envelope_spectrum":
            spectrum = envelope_spectrum
        elif domain == "spectrum":
            spectrum = rfft(x_filtered)
        else:
            return 0
        
        for k in harmonics:
            freq = k * base_freq
            idx = np.argmin(np.abs(freqs - freq))
            lower_idx = np.argmin(np.abs(freqs - freq * (1 - tolerance)))
            upper_idx = np.argmin(np.abs(freqs - freq * (1 + tolerance)))
            if lower_idx < 0 or upper_idx >= len(spectrum):
                continue
            local_spectrum = spectrum[lower_idx:upper_idx+1]
            noise_std = np.std(local_spectrum[local_spectrum < threshold * np.max(local_spectrum)])
            if np.abs(spectrum[idx]) > threshold * noise_std:
                score += np.abs(spectrum[idx])
        return score
    
    # Rule R1: Outer Race, BPFO, envelope spectrum
    # rule R1
    OR_score1 = compute_score(ff["BPFO"], [1, 2, 3, 4, 5], "envelope_spectrum", 0.02, 3)
    
    # Rule R2: Outer Race, BPFO, spectrum, modulated by fr
    # rule R2
    OR_score2 = 0
    for k in [1, 2]:
        freq = ff["fr"] + k * ff["BPFO"]
        idx = np.argmin(np.abs(freqs - freq))
        lower_idx = np.argmin(np.abs(freqs - freq * (1 - 0.02)))
        upper_idx = np.argmin(np.abs(freqs - freq * (1 + 0.02)))
        if lower_idx < 0 or upper_idx >= len(envelope_spectrum):
            continue
        local_spectrum = envelope_spectrum[lower_idx:upper_idx+1]
        noise_std = np.std(local_spectrum[local_spectrum < 2 * np.max(local_spectrum)])
        if np.abs(envelope_spectrum[idx]) > 2 * noise_std:
            OR_score2 += np.abs(envelope_spectrum[idx])
        freq = ff["fr"] - k * ff["BPFO"]
        idx = np.argmin(np.abs(freqs - freq))
        lower_idx = np.argmin(np.abs(freqs - freq * (1 - 0.02)))
        upper_idx = np.argmin(np.abs(freqs - freq * (1 + 0.02)))
        if lower_idx < 0 or upper_idx >= len(envelope_spectrum):
            continue
        local_spectrum = envelope_spectrum[lower_idx:upper_idx+1]
        noise_std = np.std(local_spectrum[local_spectrum < 2 * np.max(local_spectrum)])
        if np.abs(envelope_spectrum[idx]) > 2 * noise_std:
            OR_score2 += np.abs(envelope_spectrum[idx])
    
    # Rule R3: Inner Race, BPFI, envelope spectrum
    # rule R3
    IR_score1 = compute_score(ff["BPFI"], [1, 2, 3, 4, 5], "envelope_spectrum", 0.02, 3)
    
    # Rule R4: Inner Race, BPFI, spectrum, modulated by fr
    # rule R4
    IR_score2 = 0
    for k in [1, 2]:
        freq = ff["fr"] + k * ff["BPFI"]
        idx = np.argmin(np.abs(freqs - freq))
        lower_idx = np.argmin(np.abs(freqs - freq * (1 - 0.02)))
        upper_idx = np.argmin(np.abs(freqs - freq * (1 + 0.02)))
        if lower_idx < 0 or upper_idx >= len(envelope_spectrum):
            continue
        local_spectrum = envelope_spectrum[lower_idx:upper_idx+1]
        noise_std = np.std(local_spectrum[local_spectrum < 2 * np.max(local_spectrum)])
        if np.abs(envelope_spectrum[idx]) > 2 * noise_std:
            IR_score2 += np.abs(envelope_spectrum[idx])
        freq = ff["fr"] - k * ff["BPFI"]
        idx = np.argmin(np.abs(freqs - freq))
        lower_idx = np.argmin(np.abs(freqs - freq * (1 - 0.02)))
        upper_idx = np.argmin(np.abs(freqs - freq * (1 + 0.02)))
        if lower_idx < 0 or upper_idx >= len(envelope_spectrum):
            continue
        local_spectrum = envelope_spectrum[lower_idx:upper_idx+1]
        noise_std = np.std(local_spectrum[local_spectrum < 2 * np.max(local_spectrum)])
        if np.abs(envelope_spectrum[idx]) > 2 * noise_std:
            IR_score2 += np.abs(envelope_spectrum[idx])
    
    # Rule R5: Ball, BSF, envelope spectrum
    # rule R5
    B_score1 = compute_score(ff["BSF"], [1, 2, 3, 4, 5], "envelope_spectrum", 0.02, 3)
    
    # Rule R6: Ball, 2*BSF, spectrum
    # rule R6
    B_score2 = compute_score(2 * ff["BSF"], [1], "spectrum", 0.02, 2)
    
    return {"OR": OR_score1 + OR_score2, "IR": IR_score1 + IR_score2, "B": B_score1 + B_score2}
