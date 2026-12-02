import numpy as np
import scipy.signal as signal
import scipy.fft as fft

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
    # rule preprocessing: Compute the envelope spectrum
    analytic_signal = signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft.fft(envelope))
    
    # rule preprocessing: Compute the FFT spectrum
    fft_spectrum = np.abs(fft.fft(x))
    
    def score_fault(base_freq, harmonics_count, tolerance):
        base_bin = int(round(base_freq * len(x) / fs))
        tolerance_bins = int(round(tolerance * base_freq * len(x) / fs))
        score = 0.0
        
        for k in range(1, harmonics_count + 1):
            harmonic_freq = k * base_freq
            harmonic_bin = int(round(harmonic_freq * len(x) / fs))
            if 0 <= harmonic_bin < len(x) // 2:
                harmonic_energy = np.sum(envelope_spectrum[harmonic_bin - tolerance_bins:harmonic_bin + tolerance_bins + 1])
                sideband_energy = (
                    np.sum(envelope_spectrum[harmonic_bin - tolerance_bins - base_bin:harmonic_bin - base_bin + tolerance_bins + 1]) +
                    np.sum(envelope_spectrum[harmonic_bin + tolerance_bins + base_bin:harmonic_bin + base_bin + tolerance_bins + 1])
                )
                if sideband_energy > 0:
                    score += harmonic_energy / sideband_energy  # rule evidence and modulation
                else:
                    score += harmonic_energy  # guard against zero division
                
        return score
    
    # rule R1: Outer Race fault
    OR_score = score_fault(ff["BPFO"], 3, 0.02)
    
    # rule R2: Inner Race fault
    IR_score = score_fault(ff["BPFI"], 3, 0.02)
    
    # rule R3: Ball fault
    B_score = score_fault(ff["BSF"], 3, 0.02)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
