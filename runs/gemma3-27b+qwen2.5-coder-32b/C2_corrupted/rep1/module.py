import numpy as np
import scipy.signal
import scipy.fft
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
    # rule preprocessing
    # Bandpass filter the accelerometer signal
    lowcut = 0.5 * ff["fr"]  # Assuming lowcut is half of the shaft rotation frequency
    highcut = 5 * ff["BPFO"]  # Assuming highcut is 5 times the BPFO
    b, a = scipy.signal.butter(4, [lowcut, highcut], btype='band', fs=fs)
    x_filtered = scipy.signal.filtfilt(b, a, x)  # rule preprocessing

    # Calculate the envelope spectrum
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(scipy.fft.rfft(envelope))
    freqs = scipy.fft.rfftfreq(len(x), d=1/fs)  # rule preprocessing

    # Normalize the envelope spectrum amplitudes
    envelope_spectrum /= np.max(envelope_spectrum)  # rule preprocessing

    def score_fault(base_freq, modulation_freq, harmonics, tolerance, std_factor):
        score = 0.0
        for harmonic in range(1, harmonics + 1):
            target_freq = harmonic * base_freq
            target_idx = np.argmin(np.abs(freqs - target_freq))
            tolerance_idx = int(tolerance * target_freq / (fs / len(x)))

            # Calculate mean and std in the tolerance range
            start_idx = max(0, target_idx - tolerance_idx)
            end_idx = min(len(freqs), target_idx + tolerance_idx + 1)
            mean_amp = np.mean(envelope_spectrum[start_idx:end_idx])
            std_amp = np.std(envelope_spectrum[start_idx:end_idx])

            # Check for modulation sidebands
            if modulation_freq:
                sideband_freqs = [target_freq - modulation_freq, target_freq + modulation_freq]
                for sideband_freq in sideband_freqs:
                    sideband_idx = np.argmin(np.abs(freqs - sideband_freq))
                    sideband_tolerance_idx = int(tolerance * sideband_freq / (fs / len(x)))
                    sideband_start_idx = max(0, sideband_idx - sideband_tolerance_idx)
                    sideband_end_idx = min(len(freqs), sideband_idx + sideband_tolerance_idx + 1)
                    sideband_mean_amp = np.mean(envelope_spectrum[sideband_start_idx:sideband_end_idx])
                    sideband_std_amp = np.std(envelope_spectrum[sideband_start_idx:sideband_end_idx])

                    if sideband_std_amp > 0:
                        score += max(0, (envelope_spectrum[sideband_idx] - sideband_mean_amp) / sideband_std_amp)

            if std_amp > 0:
                score += max(0, (envelope_spectrum[target_idx] - mean_amp) / std_amp)
        return score

    # rule R1
    OR_score = score_fault(ff["BPFO"], ff["fr"], 5, 0.02, 3)
    # rule R2
    IR_score = score_fault(ff["BPFI"], ff["fr"], 5, 0.02, 3)
    # rule R3
    B_score_1 = score_fault(ff["BSF"], ff["FTF"], 5, 0.02, 3)
    # rule R4
    B_score_2 = score_fault(2 * ff["BSF"], None, 1, 0.02, 2)
    B_score = B_score_1 + B_score_2

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
