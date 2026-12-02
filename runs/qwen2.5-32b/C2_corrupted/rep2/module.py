import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, ifft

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
    # Resample to angular domain
    angular_increment = 360 / (ff["fr"] * len(x) / fs)  # degrees per sample
    angular_samples = np.arange(0, 360 * (len(x) / fs) * ff["fr"], angular_increment)
    x_angular = np.interp(angular_samples, np.linspace(0, 360 * (len(x) / fs) * ff["fr"], len(x)), x)  # rule preprocessing-1
    
    # Band-pass filtering based on kurtosis
    kurtosis = lambda data: np.mean(data**4) / (np.mean(data**2) ** 2)
    freqs = np.fft.fftfreq(len(x_angular), d=1/fs)
    fft_x = np.fft.fft(x_angular)
    kurt = kurtosis(x_angular)
    lowcut = max(freqs[np.argmax(np.abs(fft_x)) - 1], 0.1)  # approximate low frequency, ensure > 0
    highcut = min(freqs[np.argmax(np.abs(fft_x)) + 1], fs/2)  # approximate high frequency, ensure < fs/2
    if lowcut >= highcut:
        lowcut = 0.1
        highcut = fs / 2 - 0.1
    b, a = butter(5, [lowcut, highcut], btype='band', fs=fs)
    filtered_x = filtfilt(b, a, x_angular)  # rule preprocessing-2
    
    # Envelope analysis
    analytic_signal = hilbert(filtered_x)
    envelope = np.abs(analytic_signal)
    fft_env = np.fft.fft(envelope)
    freq_env = np.fft.fftfreq(len(envelope), d=1/fs)  # rule preprocessing-3
    
    # Scoring for each fault type
    scores = {"OR": 0, "IR": 0, "B": 0}
    for fault, base_freq in zip(["OR", "IR", "B"], [ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]]):
        for k in range(1, 4):  # rule R1-R3: Harmonics k*base_freq, k=1..3
            freq_bin = int(base_freq * k * len(x) / fs)
            if 0 <= freq_bin < len(fft_env):
                score = np.abs(fft_env[freq_bin])
            else:
                score = 0
            sidebands = 0
            for sideband in [-1, 1]:
                sideband_bin = freq_bin + int(ff["fr"] * sideband * len(x) / fs)
                if 0 <= sideband_bin < len(fft_env):
                    sidebands += np.abs(fft_env[sideband_bin])
            scores[fault] += score + sidebands  # rule R1-R3: Sidebands spaced by fr
    
    return scores
