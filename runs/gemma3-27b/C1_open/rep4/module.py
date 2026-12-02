import numpy as np
import scipy.signal as signal
import scipy.stats as stats
import scipy.fft as fft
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
    # rule preprocessing: high-pass filter
    cutoff = 100.0  # Hz, standard value
    b, a = signal.butter(4, cutoff / (fs / 2.0), btype='highpass')
    x_filtered = signal.filtfilt(b, a, x)

    # rule preprocessing: demodulation with bandpass filter
    resonant_frequency = 1000.0  # Hz, standard value
    bandwidth = 50.0  # Hz
    b, a = signal.butter(4, [(resonant_frequency - bandwidth / 2.0) / (fs / 2.0), (resonant_frequency + bandwidth / 2.0) / (fs / 2.0)], btype='bandpass')
    envelope = np.abs(signal.filtfilt(b, a, x_filtered))  # Envelope

    # rule preprocessing: power spectrum
    N = len(x)
    xf = fft.fftfreq(N, 1 / fs)
    yf = fft.fft(envelope)
    power_spectrum = np.abs(yf)**2

    # rule preprocessing: RMS calculation
    rms = np.sqrt(np.mean(envelope**2))

    # rule R1: OR fault
    bpfo = ff["BPFO"]
    bpfo_bin = int(round(bpfo / (fs / N)))
    bpfo_2x_bin = 2 * bpfo_bin
    bpfo_3x_bin = 3 * bpfo_bin
    
    or_score = 0.0
    if bpfo_bin < N and bpfo_2x_bin < N and bpfo_3x_bin < N:
        peak_bpfo = power_spectrum[bpfo_bin]
        peak_2x_bpfo = power_spectrum[bpfo_2x_bin]
        peak_3x_bpfo = power_spectrum[bpfo_3x_bin]
        
        if rms > 0:
            if peak_bpfo >= 3 * rms:
                or_score += 1.0
            if peak_2x_bpfo >= 3 * rms:
                or_score += 1.0
            if peak_3x_bpfo >= 3 * rms:
                or_score += 1.0
    
    # rule R2: IR fault
    bpfi = ff["BPFI"]
    bpfi_bin = int(round(bpfi / (fs / N)))
    bpfi_2x_bin = 2 * bpfi_bin
    bpfi_3x_bin = 3 * bpfi_bin

    ir_score = 0.0
    if bpfi_bin < N and bpfi_2x_bin < N and bpfi_3x_bin < N:
        peak_bpfi = power_spectrum[bpfi_bin]
        peak_2x_bpfi = power_spectrum[bpfi_2x_bin]
        peak_3x_bpfi = power_spectrum[bpfi_3x_bin]

        if rms > 0:
            if peak_bpfi >= 3 * rms:
                ir_score += 1.0
            if peak_2x_bpfi >= 3 * rms:
                ir_score += 1.0
            if peak_3x_bpfi >= 3 * rms:
                ir_score += 1.0
    
    # rule R3: B fault
    bsf = ff["BSF"]
    bsf_bin = int(round(bsf / (fs / N)))
    bsf_2x_bin = 2 * bsf_bin
    bsf_3x_bin = 3 * bsf_bin

    b_score = 0.0
    if bsf_bin < N and bsf_2x_bin < N and bsf_3x_bin < N:
        peak_bsf = power_spectrum[bsf_bin]
        peak_2x_bsf = power_spectrum[bsf_2x_bin]
        peak_3x_bsf = power_spectrum[bsf_3x_bin]

        if rms > 0:
            if peak_bsf >= 3 * rms:
                b_score += 1.0
            if peak_2x_bsf >= 3 * rms:
                b_score += 1.0
            if peak_3x_bsf >= 3 * rms:
                b_score += 1.0

    # rule R4: OR fault - RMS increase
    or_score_rms = 0.0
    if rms > 2 * np.sqrt(np.mean(x_filtered**2)):  # Compare to filtered signal RMS
        or_score_rms = 1.0
    
    # Combine scores
    or_score = max(or_score, or_score_rms)

    return {"OR": or_score, "IR": ir_score, "B": b_score}
