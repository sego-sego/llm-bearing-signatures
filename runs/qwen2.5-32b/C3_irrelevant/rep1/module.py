import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import hilbert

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
    X = np.abs(fft(x))
    
    # rule R1: Outer Race fault
    def or_fault_score():
        bpfo_bin = int(ff["BPFO"] / freq_resolution)
        score = 0
        for k in range(1, 4):  # Harmonics k*BPFO, k=1..3
            bin_index = bpfo_bin * k
            if bin_index < N:
                score += X[bin_index]
        # Sidebands spaced by fr
        fr_bin = int(ff["fr"] / freq_resolution)
        for sideband in range(1, 4):
            sideband_bin = bpfo_bin + sideband * fr_bin
            if sideband_bin < N:
                score += X[sideband_bin]
            sideband_bin = bpfo_bin - sideband * fr_bin
            if sideband_bin >= 0:
                score += X[sideband_bin]
        return score
    
    # rule R2: Inner Race fault
    def ir_fault_score():
        bpfi_bin = int(ff["BPFI"] / freq_resolution)
        score = 0
        for k in range(1, 4):  # Harmonics k*BPFI, k=1..3
            bin_index = bpfi_bin * k
            if bin_index < N:
                score += X[bin_index]
        # Sidebands spaced by fr
        fr_bin = int(ff["fr"] / freq_resolution)
        for sideband in range(1, 4):
            sideband_bin = bpfi_bin + sideband * fr_bin
            if sideband_bin < N:
                score += X[sideband_bin]
            sideband_bin = bpfi_bin - sideband * fr_bin
            if sideband_bin >= 0:
                score += X[sideband_bin]
        return score
    
    # rule R3: Ball fault
    def ball_fault_score():
        bsf_bin = int(ff["BSF"] / freq_resolution)
        score = 0
        for k in range(1, 3):  # Harmonics k*BSF, k=1..2 and 2*BSF
            bin_index = bsf_bin * k
            if bin_index < N:
                score += X[bin_index]
        # Sidebands spaced by fr
        fr_bin = int(ff["fr"] / freq_resolution)
        for sideband in range(1, 4):
            sideband_bin = bsf_bin + sideband * fr_bin
            if sideband_bin < N:
                score += X[sideband_bin]
            sideband_bin = bsf_bin - sideband * fr_bin
            if sideband_bin >= 0:
                score += X[sideband_bin]
        return score
    
    # Calculate envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))
    
    # Calculate kurtosis of the time-domain signal
    kurtosis = np.sum((x - np.mean(x))**4) / (np.var(x)**2)
    
    # Combine scores
    or_score = or_fault_score()
    ir_score = ir_fault_score()
    ball_score = ball_fault_score()
    
    return {"OR": or_score, "IR": ir_score, "B": ball_score}
