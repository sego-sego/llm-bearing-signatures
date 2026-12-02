import numpy as np
import scipy.signal as signal

def score_segment(x, fs, ff):
    # rule preprocessing: Bandpass filter the accelerometer signal
    nyquist = 0.5 * fs
    lowcut = 10 / nyquist
    highcut = 2000 / nyquist
    b, a = signal.butter(4, [lowcut, highcut], btype='band')
    x_filtered = signal.filtfilt(b, a, x)
    
    # rule preprocessing: Calculate the RMS value of the signal
    rms = np.sqrt(np.mean(x_filtered**2))
    
    # rule preprocessing: Compute the envelope spectrum
    analytic_signal = signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    f, envelope_spectrum = signal.periodogram(envelope, fs)
    
    # rule R1: Harmonics of BPFO
    bpfo_harmonics = [ff["BPFO"] * n for n in range(1, 4)]
    or_score = sum(score_harmonics(envelope_spectrum, f, bpfo_harmonics, rms, 3))
    
    # rule R2: Harmonics of BPFI
    bpfi_harmonics = [ff["BPFI"] * n for n in range(1, 4)]
    ir_score = sum(score_harmonics(envelope_spectrum, f, bpfi_harmonics, rms, 3))
    
    # rule R3: Harmonics of BSF and 4*BSF
    bsf_harmonics = [ff["BSF"] * n for n in range(1, 5)]
    b_score = sum(score_harmonics(envelope_spectrum, f, bsf_harmonics, rms, 3))
    
    # rule R4: Sidebands at fr +/- BPFO
    sidebands_bpfo = [ff["fr"] + ff["BPFO"], ff["fr"] - ff["BPFO"]]
    or_score += sum(score_sidebands(f, x_filtered, sidebands_bpfo, rms, 2, fs))
    
    # rule R5: Sidebands at fr +/- BPFI
    sidebands_bpfi = [ff["fr"] + ff["BPFI"], ff["fr"] - ff["BPFI"]]
    ir_score += sum(score_sidebands(f, x_filtered, sidebands_bpfi, rms, 2, fs))
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

def score_harmonics(spectrum, freqs, harmonics, rms, threshold):
    scores = []
    for harmonic in harmonics:
        idx = np.argmin(np.abs(freqs - harmonic))
        amp = spectrum[idx]
        score = amp / rms if rms != 0 else 0
        scores.append(score if score > threshold else 0)
    return scores

def score_sidebands(freqs, x, sidebands, rms, threshold, fs):
    f, spectrum = signal.periodogram(x, fs)
    scores = []
    for sideband in sidebands:
        idx = np.argmin(np.abs(freqs - sideband))
        amp = spectrum[idx]
        score = amp / rms if rms != 0 else 0
        scores.append(score if score > threshold else 0)
    return scores
