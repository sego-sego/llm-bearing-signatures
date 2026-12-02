import numpy as np
from scipy.signal import butter, filtfilt, hilbert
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
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a

    def apply_bandpass(x, lowcut, highcut, fs):
        b, a = butter_bandpass(lowcut, highcut, fs, order=5)
        y = filtfilt(b, a, x)
        return y

    def envelope_spectrum(x):
        analytic_signal = hilbert(x)
        amplitude_envelope = np.abs(analytic_signal)
        return amplitude_envelope

    # Preprocessing: Apply bandpass filters
    freqs = [ff["BPFO"], ff["BPFI"], ff["BSF"], 2 * ff["BSF"]]
    filtered_signals = []
    for freq in freqs:
        lowcut = freq * 0.98
        highcut = freq * 1.02
        filtered_signal = apply_bandpass(x, lowcut, highcut, fs)
        filtered_signals.append(filtered_signal)
    
    # Compute envelope spectrum
    envelope_signals = [envelope_spectrum(signal) for signal in filtered_signals]

    # Calculate FFT of envelope signals
    fft_envelope_signals = [np.abs(fft(signal)) for signal in envelope_signals]
    freqs = fftfreq(len(x), 1 / fs)

    # Scoring functions
    def score_harmonics_and_sidebands(base_freq, harmonics, fft_envelope, freqs, sideband_freq, tolerance=0.02):
        scores = []
        for k in harmonics:
            target_freq = k * base_freq
            idx = np.abs(freqs - target_freq).argmin()
            score = fft_envelope[idx]
            sideband_indices = [(freqs - (target_freq - sideband_freq)).argmin(), (freqs - (target_freq + sideband_freq)).argmin()]
            score += fft_envelope[sideband_indices[0]] + fft_envelope[sideband_indices[1]]
            scores.append(score)
        return np.mean(scores)

    # Rule R1: Outer Race fault score
    or_score = score_harmonics_and_sidebands(ff["BPFO"], [1, 2, 3], fft_envelope_signals[0], freqs, ff["fr"])  # rule R1
    
    # Rule R2: Inner Race fault score
    ir_score = score_harmonics_and_sidebands(ff["BPFI"], [1, 2, 3], fft_envelope_signals[1], freqs, ff["fr"])  # rule R2
    
    # Rule R3: Ball fault score
    b_score = score_harmonics_and_sidebands(ff["BSF"], [1, 2, 3], fft_envelope_signals[2], freqs, ff["FTF"])  # rule R3
    
    # Ensure scores are finite
    or_score = np.nan_to_num(or_score)
    ir_score = np.nan_to_num(ir_score)
    b_score = np.nan_to_num(b_score)
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
