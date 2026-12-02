import numpy as np
import scipy.signal
import scipy.fft
import scipy.stats
import math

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
    # rule preprocessing: Bandpass filter the accelerometer signal
    f_low = 100.0  # Lower cutoff frequency
    f_high = 5000.0  # Upper cutoff frequency
    b, a = scipy.signal.butter(4, [f_low / (fs / 2), f_high / (fs / 2)], btype='band')
    x_filtered = scipy.signal.filtfilt(b, a, x)

    # rule preprocessing: Calculate the envelope spectrum
    envelope = scipy.signal.hilbert(x_filtered)
    abs_envelope = np.abs(envelope)
    # rule preprocessing: Normalize the envelope spectrum amplitudes
    n = len(x)
    f = np.fft.fftfreq(n, 1 / fs)
    yf = np.fft.fft(abs_envelope)
    amplitude_spectrum = np.abs(yf) / n
    
    # Calculate the mean amplitude for baseline comparison
    mean_amplitude = np.mean(amplitude_spectrum)
    std_amplitude = np.std(amplitude_spectrum)

    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # rule R1: OR fault
    bpfo = ff["BPFO"]
    bpfo_bin = int(round(bpfo / (fs / n)))
    
    # Ensure bin index is within bounds
    if 0 <= bpfo_bin < n:
        harmonic_indices = [bpfo_bin * i for i in range(1, 6)]
        for i in harmonic_indices:
            if 0 <= i < n:
                if amplitude_spectrum[i] > mean_amplitude + 3 * std_amplitude:
                    scores["OR"] += 1.0
    
    # rule R2: IR fault
    bpfi = ff["BPFI"]
    bpfi_bin = int(round(bpfi / (fs / n)))
    
    # Ensure bin index is within bounds
    if 0 <= bpfi_bin < n:
        harmonic_indices = [bpfi_bin * i for i in range(1, 6)]
        for i in harmonic_indices:
            if 0 <= i < n:
                if amplitude_spectrum[i] > mean_amplitude + 3 * std_amplitude:
                    scores["IR"] += 1.0

    # rule R3: B fault
    bsf = ff["BSF"]
    bsf_bin = int(round(bsf / (fs / n)))
    
    # Ensure bin index is within bounds
    if 0 <= bsf_bin < n:
        harmonic_indices = [bsf_bin * i for i in range(1, 6)]
        for i in harmonic_indices:
            if 0 <= i < n:
                if amplitude_spectrum[i] > mean_amplitude + 3 * std_amplitude:
                    scores["B"] += 1.0
    
    # rule R4: B fault at 2*BSF
    two_bsf = 2 * bsf
    two_bsf_bin = int(round(two_bsf / (fs / n)))
    
    # Ensure bin index is within bounds
    if 0 <= two_bsf_bin < n:
        if amplitude_spectrum[two_bsf_bin] > mean_amplitude + 2 * std_amplitude:
            scores["B"] += 0.5  # Lower weight for this rule

    return scores
