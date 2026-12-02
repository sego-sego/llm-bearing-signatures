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
    n = len(x)
    # rule preprocessing: Filter data
    sos = signal.butter(10, 1000, 'highpass', fs=fs, output='sos')  # High-pass filter to remove low-frequency noise
    x_filtered = signal.sosfilt(sos, x)
    # rule preprocessing: Calculate RMS velocity
    rms_velocity = np.sqrt(np.mean(np.diff(x_filtered)**2))

    # rule preprocessing: Compute FFT spectrum
    f, spectrum = signal.freqz(x_filtered, a=1, fs=fs)
    spectrum = np.abs(fft.fft(x_filtered)) / n
    spectrum = spectrum[:n//2]
    f = f[:n//2]

    # rule preprocessing: Compute envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    envelope_spectrum = np.abs(fft.fft(envelope)) / n
    envelope_spectrum = envelope_spectrum[:n//2]
    f_envelope = f[:n//2]

    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # R1: OR, 1x BPFO in envelope spectrum
    bpfo_bin = int(ff["BPFO"] / (fs / n))
    if 0 <= bpfo_bin < len(envelope_spectrum):
        amplitude_bpfo = envelope_spectrum[bpfo_bin]
        scores["OR"] += amplitude_bpfo / (rms_velocity + 1e-9)  # rule R1: Amplitude of 1x BPFO is > 3x the baseline RMS amplitude
    # R2: OR, sidebands at fr +/- BPFO in spectrum
    fr_bin = int(ff["fr"] / (fs / n))
    if 0 <= fr_bin < len(spectrum):
        bpfo_bin_sideband = int(ff["BPFO"] / (fs / n))
        if 0 <= fr_bin - bpfo_bin_sideband < len(spectrum) and 0 <= fr_bin + bpfo_bin_sideband < len(spectrum):
            amplitude_sideband1 = spectrum[fr_bin - bpfo_bin_sideband]
            amplitude_sideband2 = spectrum[fr_bin + bpfo_bin_sideband]
            scores["OR"] += (amplitude_sideband1 + amplitude_sideband2) / (rms_velocity + 1e-9) # rule R2: Amplitude of sidebands is > 2x the baseline RMS amplitude
    # R3: IR, 1x BPFI in envelope spectrum
    bpfi_bin = int(ff["BPFI"] / (fs / n))
    if 0 <= bpfi_bin < len(envelope_spectrum):
        amplitude_bpfi = envelope_spectrum[bpfi_bin]
        scores["IR"] += amplitude_bpfi / (rms_velocity + 1e-9) # rule R3: Amplitude of 1x BPFI is > 3x the baseline RMS amplitude
    # R4: IR, sidebands at fr +/- BPFI in spectrum
    bpfi_bin_sideband = int(ff["BPFI"] / (fs / n))
    if 0 <= fr_bin - bpfi_bin_sideband < len(spectrum) and 0 <= fr_bin + bpfi_bin_sideband < len(spectrum):
        amplitude_sideband1 = spectrum[fr_bin - bpfi_bin_sideband]
        amplitude_sideband2 = spectrum[fr_bin + bpfi_bin_sideband]
        scores["IR"] += (amplitude_sideband1 + amplitude_sideband2) / (rms_velocity + 1e-9) # rule R4: Amplitude of sidebands is > 2x the baseline RMS amplitude
    # R5: B, 1x BSF in envelope spectrum
    bsf_bin = int(ff["BSF"] / (fs / n))
    if 0 <= bsf_bin < len(envelope_spectrum):
        amplitude_bsf = envelope_spectrum[bsf_bin]
        scores["B"] += amplitude_bsf / (rms_velocity + 1e-9) # rule R5: Amplitude of 1x BSF is > 3x the baseline RMS amplitude
    # R6: B, peak at 2*BSF in spectrum
    two_bsf = 2 * ff["BSF"]
    two_bsf_bin = int(two_bsf / (fs / n))
    if 0 <= two_bsf_bin < len(spectrum):
        amplitude_2bsf = spectrum[two_bsf_bin]
        scores["B"] += amplitude_2bsf / (rms_velocity + 1e-9) # rule R6: Amplitude of 2x BSF is > 2x the baseline RMS amplitude

    return scores
