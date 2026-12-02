import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz, hilbert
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
        analytic_signal = hilbert(x)
        return np.abs(analytic_signal)

    def power_spectrum(x):
        return np.abs(fft(x)) ** 2

    def score_fault(fault, base_freq, modulation_freq, domain):
        lowcut = base_freq * (1 - 0.02)  # rule R1, R2, R3: tolerance +-2%
        highcut = base_freq * (1 + 0.02)
        sos = butter_bandpass(lowcut, highcut, fs)
        filtered = sosfilt(sos, x)
        if domain == "envelope_spectrum":
            spec = envelope_spectrum(filtered)
        elif domain == "power_spectrum":
            spec = power_spectrum(filtered)
        else:
            return 0.0  # invalid domain
        mod_index = int(modulation_freq / (fs / len(x)))
        scores = [spec[i] for i in range(mod_index, len(spec), mod_index)]
        return np.mean(scores) if scores else 0.0

    OR_score = score_fault("OR", ff["BPFO"], ff["fr"], "envelope_spectrum")  # rule R1
    IR_score = score_fault("IR", ff["BPFI"], ff["fr"], "envelope_spectrum")  # rule R2
    B_score = score_fault("B", ff["BSF"], ff["FTF"], "envelope_spectrum")  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
