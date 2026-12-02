import numpy as np
from scipy.signal import hilbert, butter, filtfilt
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
    
    # rule preprocessing
    # Resample signal to constant angular increments
    resampled_x = x  # Placeholder: actual resampling would depend on specific angular data, not provided here.
    
    # Bandpass filter signal
    lowcut = 0.1 * fs
    highcut = 1000  # Arbitrary upper limit, should be domain-specific
    if lowcut < highcut:
        b, a = butter(4, [lowcut, highcut], btype='band', fs=fs)
        filtered_x = filtfilt(b, a, resampled_x)
    else:
        filtered_x = x  # If lowcut is not less than highcut, do not filter
    
    # Generate envelope spectrum
    analytic_signal = hilbert(filtered_x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))
    f = fftfreq(len(envelope), 1/fs)
    
    # Calculate spectral kurtosis
    sk = np.zeros_like(envelope_spectrum)
    win_size = 256  # Window size for spectral kurtosis calculation
    for i in range(win_size, len(envelope_spectrum) - win_size):
        window = envelope_spectrum[i-win_size:i+win_size]
        sk[i] = np.mean(window**4) / (np.mean(window**2)**2) - 3
    
    # Determine optimal demodulation band
    optimal_band = np.where(sk == np.max(sk))[0]
    if len(optimal_band) > 0:
        optimal_band = optimal_band[0]
    else:
        optimal_band = len(envelope_spectrum) // 2  # Default to center if no peak found
    
    # rule R1
    OR_score = 0
    for k in range(1, 10):  # Check harmonics up to 10th
        freq = k * ff["BPFO"]
        idx = int(round(freq / (fs / len(envelope_spectrum))))
        sideband_width = int(round(ff["fr"] / (fs / len(envelope_spectrum))))
        OR_score += np.max(envelope_spectrum[max(0, idx - sideband_width):min(len(envelope_spectrum), idx + sideband_width)])
    
    # rule R2
    IR_score = 0
    for k in range(1, 10):  # Check harmonics up to 10th
        freq = k * ff["BPFI"]
        idx = int(round(freq / (fs / len(envelope_spectrum))))
        sideband_width = int(round(ff["fr"] / (fs / len(envelope_spectrum))))
        IR_score += np.max(envelope_spectrum[max(0, idx - sideband_width):min(len(envelope_spectrum), idx + sideband_width)])
    
    # rule R3
    B_score = 0
    for k in range(1, 10):  # Check harmonics up to 10th
        freq = k * ff["BSF"]
        idx = int(round(freq / (fs / len(envelope_spectrum))))
        sideband_width = int(round(ff["FTF"] / (fs / len(envelope_spectrum))))
        B_score += np.max(envelope_spectrum[max(0, idx - sideband_width):min(len(envelope_spectrum), idx + sideband_width)])
    
    # rule R4
    OR_score_alt = 0
    for k in range(1, 10):  # Check harmonics up to 10th
        freq = k * ff["fr"]
        idx = int(round(freq / (fs / len(envelope_spectrum))))
        sideband_width = int(round(ff["BPFO"] / (fs / len(envelope_spectrum))))
        OR_score_alt += np.max(np.abs(fft(filtered_x))[max(0, idx - sideband_width):min(len(envelope_spectrum), idx + sideband_width)])
    
    # Combine scores
    OR_score = max(OR_score, OR_score_alt)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
