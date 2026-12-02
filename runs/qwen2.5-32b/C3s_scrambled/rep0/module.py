import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz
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
        sos = butter(order, [low, high], analog=False, btype='band', output='sos')
        return sos

    def envelope_spectrum(x):
        # Hilbert transform to get envelope
        analytic_signal = np.abs(np.fft.fftshift(np.fft.fft(x)))
        return analytic_signal

    def score_harmonics(freq, harmonics, envelope, fs, tolerance=0.02):
        scores = []
        for k in harmonics:
            target_bin = int(freq * k * len(x) / fs)
            lower_bin = max(0, int((freq * k * (1 - tolerance)) * len(x) / fs))
            upper_bin = min(len(envelope) - 1, int((freq * k * (1 + tolerance)) * len(x) / fs))
            baseline = np.mean(envelope[lower_bin:target_bin])
            score = np.max(envelope[target_bin:upper_bin + 1]) / baseline if baseline > 0 else 0
            scores.append(score)
        return max(scores)

    sos_bpfo = butter_bandpass(ff["BPFO"] * 0.9, ff["BPFO"] * 1.1, fs)
    sos_bpfi = butter_bandpass(ff["BPFI"] * 0.9, ff["BPFI"] * 1.1, fs)
    sos_bsf = butter_bandpass(ff["BSF"] * 0.9, ff["BSF"] * 1.1, fs)
    sos_ftf = butter_bandpass(ff["FTF"] * 0.9, ff["FTF"] * 1.1, fs)

    x_bpfo = sosfilt(sos_bpfo, x)
    x_bpfi = sosfilt(sos_bpfi, x)
    x_bsf = sosfilt(sos_bsf, x)
    x_ftf = sosfilt(sos_ftf, x)

    env_bpfo = envelope_spectrum(x_bpfo)
    env_bpfi = envelope_spectrum(x_bpfi)
    env_bsf = envelope_spectrum(x_bsf)

    or_score = score_harmonics(ff["BPFO"], [1, 2, 3], env_bpfo, fs)  # rule R1
    ir_score = score_harmonics(ff["BPFI"], [1, 2, 3], env_bpfi, fs)  # rule R2
    b_score = score_harmonics(ff["BSF"], [1, 2], env_bsf, fs)  # rule R3

    return {"OR": or_score, "IR": ir_score, "B": b_score}
