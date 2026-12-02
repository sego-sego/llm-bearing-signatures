import numpy as np
import scipy.signal
import scipy.stats
import scipy.fft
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
    n = len(x)
    # rule preprocessing: Resample signal to a constant angular domain. Not implemented as it requires more info.
    # rule preprocessing: Bandpass filter signal around hypothesized resonance frequency. Not implemented.
    # rule preprocessing: Demodulate the filtered signal. Not implemented.

    # Calculate the spectrum
    spectrum = scipy.fft.fft(x)
    freqs = scipy.fft.fftfreq(n, 1/fs)
    
    # rule R4: Increased energy at FTF and its harmonics
    ftf_index = np.argmin(np.abs(freqs - ff["FTF"]))
    ftf_index = max(0, min(n - 1, ftf_index)) # Keep index within bounds
    ftf_amplitude = np.abs(spectrum[ftf_index])
    
    # Calculate the envelope spectrum
    envelope = scipy.signal.hilbert(x)
    abs_envelope = np.abs(envelope)
    envelope_spectrum = scipy.fft.fft(abs_envelope)
    envelope_freqs = scipy.fft.fftfreq(n, 1/fs)
    
    # rule R1: OR fault
    bpfo_index = np.argmin(np.abs(envelope_freqs - ff["BPFO"]))
    bpfo_index = max(0, min(n - 1, bpfo_index))
    bpfo_amplitude = np.abs(envelope_spectrum[bpfo_index])

    # rule R2: IR fault
    bpfi_index = np.argmin(np.abs(envelope_freqs - ff["BPFI"]))
    bpfi_index = max(0, min(n - 1, bpfi_index))
    bpfi_amplitude = np.abs(envelope_spectrum[bpfi_index])
    
    # rule R3: B fault
    bsf_index = np.argmin(np.abs(envelope_freqs - ff["BSF"]))
    bsf_index = max(0, min(n - 1, bsf_index))
    bsf_amplitude = np.abs(envelope_spectrum[bsf_index])

    # Calculate scores (using a simple amplitude threshold as a proxy for "significantly higher")
    # Baseline amplitude is assumed to be 1 for now.
    or_score = max(0.0, bpfo_amplitude - 1.0)
    ir_score = max(0.0, bpfi_amplitude - 1.0)
    b_score = max(0.0, bsf_amplitude - 1.0)

    return {"OR": or_score, "IR": ir_score, "B": b_score}
