import numpy as np
from scipy.signal import hilbert, butter, filtfilt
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
    # Preprocessing: Generate the envelope spectrum using the Hilbert transform
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    
    # Generate the envelope spectrum
    envelope_spectrum = np.abs(fft(envelope))
    
    # Frequency resolution
    freqs = fftfreq(len(x), 1/fs)
    freq_res = fs / len(x)
    
    def score_fault(fault, base_freq, harmonics, modulation_freq):
        score = 0
        for k in harmonics:
            target_freq = k * base_freq
            idx = int(target_freq / freq_res)
            idx = np.clip(idx, 0, len(freqs) - 1)
            score += envelope_spectrum[idx]
            # rule for sidebands spaced by modulation_freq
            sideband_idx = idx + int(modulation_freq / freq_res)
            sideband_idx = np.clip(sideband_idx, 0, len(freqs) - 1)
            score += envelope_spectrum[sideband_idx]
        return score
    
    # rule R1: Outer Race Fault
    OR_score = score_fault("OR", ff["BPFO"], range(1, 4), ff["fr"])
    
    # rule R2: Inner Race Fault
    IR_score = score_fault("IR", ff["BPFI"], range(1, 4), ff["fr"])
    
    # rule R3: Ball Fault
    B_score = score_fault("B", ff["BSF"], [1, 2, 3], ff["FTF"])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
