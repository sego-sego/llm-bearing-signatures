import numpy as np
from scipy.signal import butter, lfilter, hilbert
from scipy.fft import fft, ifft, fftfreq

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

    def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        y = lfilter(b, a, data)
        return y

    def envelope_detection(x):
        analytic_signal = hilbert(x)
        return np.abs(analytic_signal)

    def get_harmonics(signal, base_freq, fs, num_harmonics=3):
        N = len(signal)
        freqs = fftfreq(N, 1/fs)[:N//2]
        harmonics = []
        for k in range(1, num_harmonics + 1):
            target_freq = k * base_freq
            idx = np.argmin(np.abs(freqs - target_freq))
            harmonics.append(np.abs(fft(signal)[idx]))
        return harmonics

    def get_cepstrum(signal):
        return ifft(np.log(np.abs(fft(signal)) + 1e-10))

    # Rule R1
    lowcut = ff["BPFO"] - 0.02 * ff["BPFO"]
    highcut = ff["BPFO"] + 0.02 * ff["BPFO"]
    filtered_x = butter_bandpass_filter(x, lowcut, highcut, fs)
    envelope = envelope_detection(filtered_x)
    harmonics_BPFO = get_harmonics(envelope, ff["BPFO"], fs)
    OR_score = np.mean(harmonics_BPFO)  # rule R1

    # Rule R2
    lowcut = ff["BPFI"] - 0.02 * ff["BPFI"]
    highcut = ff["BPFI"] + 0.02 * ff["BPFI"]
    filtered_x = butter_bandpass_filter(x, lowcut, highcut, fs)
    envelope = envelope_detection(filtered_x)
    harmonics_BPFI = get_harmonics(envelope, ff["BPFI"], fs)
    IR_score = np.mean(harmonics_BPFI)  # rule R2

    # Rule R3
    lowcut = ff["BSF"] - 0.01 * ff["BSF"]
    highcut = ff["BSF"] + 0.01 * ff["BSF"]
    filtered_x = butter_bandpass_filter(x, lowcut, highcut, fs)
    harmonics_BSF = get_harmonics(filtered_x, ff["BSF"], fs)
    B_score = np.mean(harmonics_BSF)  # rule R3

    # Rule R4
    cepstrum = get_cepstrum(x)
    lowcut = 2 * ff["BSF"] - 0.01 * 2 * ff["BSF"]
    highcut = 2 * ff["BSF"] + 0.01 * 2 * ff["BSF"]
    filtered_cepstrum = butter_bandpass_filter(cepstrum, lowcut, highcut, fs)
    cepstrum_harmonics = get_harmonics(filtered_cepstrum, 2 * ff["BSF"], fs)
    B_score += np.mean(cepstrum_harmonics)  # rule R4

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
