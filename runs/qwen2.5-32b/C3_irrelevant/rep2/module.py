import numpy as np
from scipy.signal import hilbert, find_peaks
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
    # Compute the envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))
    
    # Compute the spectral lines for BPFO, BPFI, BSF, 2*BSF, FTF, and fr
    freqs = fftfreq(len(x), 1/fs)
    freq_indices = {k: np.round(ff[k] / (fs / len(x))).astype(int) for k in ff}
    
    # rule R1
    or_harmonics = np.array([envelope_spectrum[freq_indices["BPFO"] * k] for k in range(1, 4)])
    or_sidebands = np.mean([envelope_spectrum[freq_indices["BPFO"] * k + freq_indices["fr"] * i] 
                            for i in [-1, 1] for k in range(1, 4)])
    or_score = np.mean(or_harmonics) + or_sidebands
    
    # rule R2
    ir_harmonics = np.array([envelope_spectrum[freq_indices["BPFI"] * k] for k in range(1, 4)])
    ir_sidebands = np.mean([envelope_spectrum[freq_indices["BPFI"] * k + freq_indices["fr"] * i] 
                            for i in [-1, 1] for k in range(1, 4)])
    ir_score = np.mean(ir_harmonics) + ir_sidebands
    
    # rule R3
    bsf_harmonics = np.array([envelope_spectrum[freq_indices["BSF"] * k] for k in range(1, 4)] + 
                             [envelope_spectrum[2 * freq_indices["BSF"]]])
    bsf_sidebands = np.mean([envelope_spectrum[freq_indices["BSF"] * k + freq_indices["fr"] * i] 
                             for i in [-1, 1] for k in range(1, 4)])
    bsf_score = np.mean(bsf_harmonics) + bsf_sidebands
    
    return {"OR": or_score, "IR": ir_score, "B": bsf_score}
