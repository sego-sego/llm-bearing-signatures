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
    # rule preprocessing: Resample signal to constant angular increments - Not implemented, assuming constant sampling rate
    # rule preprocessing: Bandpass filter signal - Not implemented, focusing on envelope analysis
    # rule preprocessing: Generate envelope spectrum
    envelope = scipy.signal.hilbert(x)
    abs_envelope = np.abs(envelope)
    # rule preprocessing: Calculate spectral kurtosis - Not implemented, envelope spectrum is used directly
    
    # Calculate FFT of the envelope
    N = n
    f = np.fft.fftfreq(N, 1/fs)
    envelope_fft = np.fft.fft(abs_envelope)
    envelope_fft_abs = np.abs(envelope_fft)

    # Helper function to find peak amplitude near a frequency
    def find_peak_amplitude(frequency, tolerance=0.02):
        bin_index = int(frequency * n / fs)
        lower_bin = max(0, bin_index - int(tolerance * frequency * n / fs))
        upper_bin = min(n, bin_index + int(tolerance * frequency * n / fs) + 1)
        return np.max(envelope_fft_abs[lower_bin:upper_bin])

    # rule R1: OR
    or_score = 0.0
    for k in range(1, 4):  # Check first 3 harmonics
        harmonic_freq = k * ff["BPFO"]
        peak_amplitude = find_peak_amplitude(harmonic_freq)
        or_score += peak_amplitude
    
    # rule R2: IR
    ir_score = 0.0
    for k in range(1, 4):  # Check first 3 harmonics
        harmonic_freq = k * ff["BPFI"]
        peak_amplitude = find_peak_amplitude(harmonic_freq)
        ir_score += peak_amplitude

    # rule R3: B
    b_score = 0.0
    for k in range(1, 4):  # Check first 3 harmonics
        harmonic_freq = k * ff["BSF"]
        peak_amplitude = find_peak_amplitude(harmonic_freq)
        b_score += peak_amplitude

    # rule R4: OR - sidebands around shaft speed
    or_sideband_score = 0.0
    for k in range(1, 3):  # Check first 2 harmonics of shaft speed
        harmonic_freq = k * ff["fr"]
        sideband_freq1 = harmonic_freq + ff["BPFO"]
        sideband_freq2 = harmonic_freq - ff["BPFO"]
        peak_amplitude1 = find_peak_amplitude(sideband_freq1)
        peak_amplitude2 = find_peak_amplitude(sideband_freq2)
        or_sideband_score += peak_amplitude1 + peak_amplitude2
    
    or_score += or_sideband_score

    return {"OR": or_score, "IR": ir_score, "B": b_score}
