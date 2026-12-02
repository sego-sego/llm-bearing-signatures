import numpy as np
import scipy.signal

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
    # rule preprocessing
    # Bandpass filter the accelerometer signal
    fnyq = 0.5 * fs
    lowcut = 10 / fnyq  # Assuming a low cutoff of 10 Hz
    highcut = 1000 / fnyq  # Assuming a high cutoff of 1000 Hz
    b, a = scipy.signal.butter(4, [lowcut, highcut], btype='band')
    x_filtered = scipy.signal.filtfilt(b, a, x)

    # Calculate the RMS value of the signal
    rms_value = np.sqrt(np.mean(x_filtered**2))

    # Compute the envelope spectrum
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    freqs = np.fft.rfftfreq(len(x), d=1/fs)
    envelope_spectrum = np.fft.rfft(envelope)

    # rule R1
    OR_score = 0
    for n in range(1, 4):
        bpfo_harmonic = n * ff["BPFO"]
        bpfo_bin = int(np.round(bpfo_harmonic / (fs / len(x))))
        if 0 <= bpfo_bin < len(freqs):
            OR_score += (envelope_spectrum[bpfo_bin] > 3 * rms_value)

    # rule R2
    IR_score = 0
    for n in range(1, 4):
        bpfi_harmonic = n * ff["BPFI"]
        bpfi_bin = int(np.round(bpfi_harmonic / (fs / len(x))))
        if 0 <= bpfi_bin < len(freqs):
            IR_score += (envelope_spectrum[bpfi_bin] > 3 * rms_value)

    # rule R3
    B_score = 0
    for n in range(1, 4):
        bsf_harmonic = n * ff["BSF"]
        bsf_bin = int(np.round(bsf_harmonic / (fs / len(x))))
        if 0 <= bsf_bin < len(freqs):
            B_score += (envelope_spectrum[bsf_bin] > 3 * rms_value)
    bsf_2x = 2 * ff["BSF"]
    bsf_2x_bin = int(np.round(bsf_2x / (fs / len(x))))
    if 0 <= bsf_2x_bin < len(freqs):
        B_score += (envelope_spectrum[bsf_2x_bin] > 3 * rms_value)

    # rule R4
    for n in range(1, 4):
        bpfo_harmonic = n * ff["BPFO"]
        sideband_pos = ff["fr"] + bpfo_harmonic
        sideband_neg = ff["fr"] - bpfo_harmonic
        sideband_pos_bin = int(np.round(sideband_pos / (fs / len(x))))
        sideband_neg_bin = int(np.round(sideband_neg / (fs / len(x))))
        if 0 <= sideband_pos_bin < len(freqs):
            OR_score += (envelope_spectrum[sideband_pos_bin] > 2 * rms_value)
        if 0 <= sideband_neg_bin < len(freqs):
            OR_score += (envelope_spectrum[sideband_neg_bin] > 2 * rms_value)

    # rule R5
    for n in range(1, 4):
        bpfi_harmonic = n * ff["BPFI"]
        sideband_pos = ff["fr"] + bpfi_harmonic
        sideband_neg = ff["fr"] - bpfi_harmonic
        sideband_pos_bin = int(np.round(sideband_pos / (fs / len(x))))
        sideband_neg_bin = int(np.round(sideband_neg / (fs / len(x))))
        if 0 <= sideband_pos_bin < len(freqs):
            IR_score += (envelope_spectrum[sideband_pos_bin] > 2 * rms_value)
        if 0 <= sideband_neg_bin < len(freqs):
            IR_score += (envelope_spectrum[sideband_neg_bin] > 2 * rms_value)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
