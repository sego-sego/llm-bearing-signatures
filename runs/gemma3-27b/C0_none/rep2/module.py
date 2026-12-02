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
    # rule preprocessing: Filter signal
    b, a = signal.butter(4, 1000 / fs, btype='highpass')  # High-pass filter at 1 kHz
    x_filtered = signal.filtfilt(b, a, x)

    # rule preprocessing: Compute envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    # rule preprocessing: Compute power spectrum
    spectrum, _ = signal.periodogram(x_filtered, fs, nfft=n)
    envelope_spectrum, _ = signal.periodogram(envelope, fs, nfft=n)

    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # Helper function to calculate amplitude at a frequency
    def get_amplitude(freq, spectrum):
        bin_index = int(freq / (fs / n))
        if 0 <= bin_index < n:
            return spectrum[bin_index]
        else:
            return 0.0

    # Helper function to calculate average spectrum amplitude excluding frequencies
    def avg_spectrum_exclude(spectrum, frequencies):
        valid_indices = []
        for i in range(len(spectrum)):
            freq = i * (fs / n)
            is_excluded = False
            for f in frequencies:
                if math.isclose(freq, f, rel_tol=0.05) or math.isclose(freq, 2 * f, rel_tol=0.05):
                    is_excluded = True
                    break
            if not is_excluded:
                valid_indices.append(i)
        if len(valid_indices) > 0:
            return np.mean(spectrum[valid_indices])
        else:
            return 0.0

    # Rule R1: OR - 1x and 2x BPFO in envelope spectrum
    bpfo_1x_amp = get_amplitude(ff["BPFO"], envelope_spectrum)
    bpfo_2x_amp = get_amplitude(2 * ff["BPFO"], envelope_spectrum)
    avg_amp = avg_spectrum_exclude(envelope_spectrum, [ff["fr"], ff["FTF"]])
    if avg_amp > 0:
        if bpfo_1x_amp > 2.5 * avg_amp:
            scores["OR"] = bpfo_1x_amp / (2.5 * avg_amp)
        if bpfo_2x_amp > 2.5 * avg_amp:
            scores["OR"] = max(scores["OR"], bpfo_2x_amp / (2.5 * avg_amp))

    # Rule R2: OR - Sidebands at fr +/- BPFO, fr +/- 2*BPFO in spectrum
    noise_floor = np.median(spectrum)
    sideband_1_amp = get_amplitude(ff["fr"] + ff["BPFO"], spectrum)
    sideband_2_amp = get_amplitude(ff["fr"] - ff["BPFO"], spectrum)
    sideband_3_amp = get_amplitude(ff["fr"] + 2 * ff["BPFO"], spectrum)
    sideband_4_amp = get_amplitude(ff["fr"] - 2 * ff["BPFO"], spectrum)
    max_sideband_amp = max(sideband_1_amp, sideband_2_amp, sideband_3_amp, sideband_4_amp)
    if noise_floor > 0:
        if max_sideband_amp > 2 * noise_floor:
            scores["OR"] = max(scores["OR"], max_sideband_amp / (2 * noise_floor))

    # Rule R3: IR - 1x and 2x BPFI in envelope spectrum
    bpfi_1x_amp = get_amplitude(ff["BPFI"], envelope_spectrum)
    bpfi_2x_amp = get_amplitude(2 * ff["BPFI"], envelope_spectrum)
    if avg_amp > 0:
        if bpfi_1x_amp > 2.5 * avg_amp:
            scores["IR"] = bpfi_1x_amp / (2.5 * avg_amp)
        if bpfi_2x_amp > 2.5 * avg_amp:
            scores["IR"] = max(scores["IR"], bpfi_2x_amp / (2.5 * avg_amp))

    # Rule R4: IR - Sidebands at fr +/- BPFI, fr +/- 2*BPFI in spectrum
    sideband_1_amp = get_amplitude(ff["fr"] + ff["BPFI"], spectrum)
    sideband_2_amp = get_amplitude(ff["fr"] - ff["BPFI"], spectrum)
    sideband_3_amp = get_amplitude(ff["fr"] + 2 * ff["BPFI"], spectrum)
    sideband_4_amp = get_amplitude(ff["fr"] - 2 * ff["BPFI"], spectrum)
    max_sideband_amp = max(sideband_1_amp, sideband_2_amp, sideband_3_amp, sideband_4_amp)
    if noise_floor > 0:
        if max_sideband_amp > 2 * noise_floor:
            scores["IR"] = max(scores["IR"], max_sideband_amp / (2 * noise_floor))

    # Rule R5: B - 1x and 2x BSF in envelope spectrum
    bsf_1x_amp = get_amplitude(ff["BSF"], envelope_spectrum)
    bsf_2x_amp = get_amplitude(2 * ff["BSF"], envelope_spectrum)
    if avg_amp > 0:
        if bsf_1x_amp > 2.5 * avg_amp:
            scores["B"] = bsf_1x_amp / (2.5 * avg_amp)
        if bsf_2x_amp > 2.5 * avg_amp:
            scores["B"] = max(scores["B"], bsf_2x_amp / (2.5 * avg_amp))

    # Rule R6: B - 2x BSF compared to 1x BSF in envelope spectrum
    if bsf_1x_amp > 0:
        bsf_2x_amp = get_amplitude(2 * ff["BSF"], envelope_spectrum)
        if bsf_2x_amp > 2 * bsf_1x_amp:
            scores["B"] = max(scores["B"], bsf_2x_amp / (2 * bsf_1x_amp))

    return scores
