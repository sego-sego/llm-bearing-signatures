import numpy as np
from scipy.signal import hilbert
from scipy.fft import fft, ifft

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
    def envelope_spectrum(x, fs):
        analytic_signal = hilbert(x)
        amplitude_envelope = np.abs(analytic_signal)
        return np.abs(fft(amplitude_envelope))
    
    def cepstrum(x, fs):
        return ifft(np.log(np.abs(fft(x)))).real
    
    def score_harmonics(frequencies, spectrum, fs, tolerance=0.02):
        scores = []
        for f in frequencies:
            idx = int(f / fs * len(spectrum))
            idx_range = int(tolerance * f * len(spectrum) / fs)
            start_idx = max(0, idx - idx_range)
            end_idx = min(len(spectrum), idx + idx_range)
            if start_idx < end_idx:
                scores.append(np.max(spectrum[start_idx:end_idx]))
            else:
                scores.append(0)
        return np.sum(scores)
    
    envelope_spec = envelope_spectrum(x, fs)  # rule R1, R2
    cepstrum_spec = cepstrum(x, fs)  # rule R3
    
    # Outer Race Fault
    bpfo_harmonics = [ff["BPFO"] * k for k in range(1, 4)]
    or_score = score_harmonics(bpfo_harmonics, envelope_spec, fs)  # rule R1
    
    # Inner Race Fault
    bpfi_harmonics = [ff["BPFI"] * k for k in range(1, 4)]
    ir_score = score_harmonics(bpfi_harmonics, envelope_spec, fs)  # rule R2
    
    # Ball Fault
    bsf_harmonics = [ff["BSF"] * k for k in range(1, 2)]
    b_score = score_harmonics(bsf_harmonics, cepstrum_spec, fs)  # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
