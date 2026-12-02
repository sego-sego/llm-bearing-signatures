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
    # Preprocessing: High-pass filter at 2*fr
    nyquist = 0.5 * fs
    highcut = 2 * ff["fr"]
    b, a = butter(4, highcut / nyquist, btype='highpass')
    x_filtered = filtfilt(b, a, x)  # rule preprocessing
    
    # Compute envelope spectrum
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))  # rule preprocessing
    
    # Compute cepstrum
    cepstrum = np.abs(fft(np.log(np.abs(fft(x_filtered)))))  # rule preprocessing
    
    # Frequency resolution
    freq_res = fs / len(x_filtered)
    
    # Helper function to get the indices of the harmonics and sidebands
    def get_indices(freq, harmonics, sidebands, tolerance):
        indices = []
        for k in harmonics:
            base_idx = int(freq * k / freq_res)
            for s in sidebands:
                sideband_idx = int(s / freq_res)
                indices.append(base_idx + sideband_idx)
                indices.append(base_idx - sideband_idx)
        return [idx for idx in indices if 0 <= idx < len(envelope_spectrum)]
    
    # Rule R1: Outer race fault
    or_indices = get_indices(ff["BPFO"], [1, 2, 3], [ff["fr"], -ff["fr"]], 0.02)
    or_evidence = np.mean(envelope_spectrum[or_indices])  # rule R1
    
    # Rule R2: Inner race fault
    ir_indices = get_indices(ff["BPFI"], [1, 2, 3], [ff["fr"], -ff["fr"]], 0.02)
    ir_evidence = np.mean(envelope_spectrum[ir_indices])  # rule R2
    
    # Rule R3: Ball fault
    b_indices = get_indices(ff["BSF"], [1, 2, 3], [ff["FTF"], -ff["FTF"]], 0.02)
    b_evidence = np.mean(envelope_spectrum[b_indices])  # rule R3
    
    return {"OR": or_evidence, "IR": ir_evidence, "B": b_evidence}
