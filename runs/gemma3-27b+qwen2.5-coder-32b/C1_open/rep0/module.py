import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis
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
    # Preprocessing: Resample signal to constant angular increments
    # rule preprocessing
    N = len(x)
    resampled_x = x  # Placeholder, actual resampling would be done here if needed

    # Preprocessing: Bandpass filter signal
    # rule preprocessing
    lowcut = ff["BPFO"] * 0.5
    highcut = ff["BPFI"] * 1.5
    b, a = butter(4, [lowcut, highcut], btype='band', fs=fs)
    filtered_x = filtfilt(b, a, resampled_x)

    # Preprocessing: Demodulate signal using Hilbert transform
    # rule preprocessing
    analytic_signal = hilbert(filtered_x)
    envelope = np.abs(analytic_signal)

    # Compute FFT of the envelope
    envelope_fft = fft(envelope)
    freqs = fftfreq(N, 1/fs)

    # Rule R1: Harmonics of BPFO with sidebands spaced by shaft rotation frequency (fr)
    # rule R1
    OR_score = 0
    bpfo_idx = np.argmin(np.abs(freqs - ff["BPFO"]))
    for harmonic in range(1, 4):
        harmonic_freq = harmonic * ff["BPFO"]
        harmonic_idx = np.argmin(np.abs(freqs - harmonic_freq))
        sideband_freqs = [harmonic_freq + k * ff["fr"] for k in [-1, 1]]
        sideband_indices = [np.argmin(np.abs(freqs - f)) for f in sideband_freqs]
        harmonic_amp = np.abs(envelope_fft[harmonic_idx])
        sideband_amps = [np.abs(envelope_fft[idx]) for idx in sideband_indices]
        baseline = np.mean([np.abs(envelope_fft[i]) for i in range(N) if not (i in [harmonic_idx] + sideband_indices)])
        if harmonic_amp > 3 * baseline and all(sb_amp > baseline for sb_amp in sideband_amps):
            OR_score += harmonic_amp / (baseline + 1e-6)

    # Rule R2: Harmonics of BPFI with sidebands spaced by shaft rotation frequency (fr)
    # rule R2
    IR_score = 0
    bpfi_idx = np.argmin(np.abs(freqs - ff["BPFI"]))
    for harmonic in range(1, 4):
        harmonic_freq = harmonic * ff["BPFI"]
        harmonic_idx = np.argmin(np.abs(freqs - harmonic_freq))
        sideband_freqs = [harmonic_freq + k * ff["fr"] for k in [-1, 1]]
        sideband_indices = [np.argmin(np.abs(freqs - f)) for f in sideband_freqs]
        harmonic_amp = np.abs(envelope_fft[harmonic_idx])
        sideband_amps = [np.abs(envelope_fft[idx]) for idx in sideband_indices]
        baseline = np.mean([np.abs(envelope_fft[i]) for i in range(N) if not (i in [harmonic_idx] + sideband_indices)])
        if harmonic_amp > 3 * baseline and all(sb_amp > baseline for sb_amp in sideband_amps):
            IR_score += harmonic_amp / (baseline + 1e-6)

    # Rule R3: Harmonics of BSF modulated by FTF
    # rule R3
    B_score = 0
    bsf_idx = np.argmin(np.abs(freqs - ff["BSF"]))
    for harmonic in range(1, 4):
        harmonic_freq = harmonic * ff["BSF"]
        harmonic_idx = np.argmin(np.abs(freqs - harmonic_freq))
        modulation_freqs = [harmonic_freq + k * ff["FTF"] for k in [-1, 1]]
        modulation_indices = [np.argmin(np.abs(freqs - f)) for f in modulation_freqs]
        harmonic_amp = np.abs(envelope_fft[harmonic_idx])
        modulation_amps = [np.abs(envelope_fft[idx]) for idx in modulation_indices]
        baseline = np.mean([np.abs(envelope_fft[i]) for i in range(N) if not (i in [harmonic_idx] + modulation_indices)])
        if harmonic_amp > 2 * baseline and all(mod_amp > baseline for mod_amp in modulation_amps):
            B_score += harmonic_amp / (baseline + 1e-6)

    # Rule R4: Increased kurtosis in the frequency band around BPFO
    # rule R4
    bpfo_band_indices = np.where((freqs >= ff["BPFO"] * 0.8) & (freqs <= ff["BPFO"] * 1.2))[0]
    bpfo_band = envelope[bpfo_band_indices]
    kurt_bpfo = kurtosis(bpfo_band, fisher=False)
    baseline_kurtosis = kurtosis(envelope, fisher=False)
    if kurt_bpfo > 1.5 * baseline_kurtosis:
        OR_score += kurt_bpfo / (baseline_kurtosis + 1e-6)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
