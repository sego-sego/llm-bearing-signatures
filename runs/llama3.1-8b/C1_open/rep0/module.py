import numpy as np
from scipy.signal import butter, lfilter, hilbert
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis
import math

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)

def score_segment(x, fs, ff):
    # rule "preprocessing-1"
    # Select higher bearing mode
    x = np.abs(x)  # Take absolute value to amplify bearing fault signal

    # rule "preprocessing-2"
    # Use high-frequency window close to accelerometer resonance
    x = x[:int(len(x) / 2)]

    # rule "preprocessing-3"
    # Apply band-pass filtering based on kurtosis
    kurtosis_values = []
    for lowcut, highcut in [(50, 100), (100, 150), (150, 200)]:
        filtered = butter_bandpass_filter(x, lowcut, highcut, fs)
        kurtosis_values.append(kurtosis(filtered, axis=0))
    kurtosis_values = np.array(kurtosis_values)

    # rule "preprocessing-4"
    # Remove phase averages from resampled data
    x = np.unwrap(np.angle(hilbert(x)))

    # rule "preprocessing-5"
    # Apply de-phasing process
    x = np.unwrap(np.angle(hilbert(x)))

    evidence = {"OR": 0, "IR": 0, "B": 0}

    if "R1" in ff and ff["R1"]:
        r1 = ff["R1"]
        x_env = np.abs(hilbert(x))
        freqs = fftfreq(len(x), 1 / fs)
        peaks, _ = scipy.signal.find_peaks(x_env, height=1.5 * np.max(x_env))
        for k in range(1, 4):
            for n in range(-2, 3):
                evidence["OR"] += np.sum(np.abs(x_env[peaks] - 2.5 * np.max(x_env)) < 0.02 * np.max(x_env))
        freqs = fftfreq(len(x), 1 / fs)
        sidebands = []
        for n in range(-2, 3):
            sidebands.append(ff["fr"] + n * ff["fr"])
        for peak in peaks:
            for sideband in sidebands:
                if abs(freqs[peak] - sideband) < 0.02 * ff["fr"]:
                    evidence["OR"] += 1

    if "R2" in ff and ff["R2"]:
        r2 = ff["R2"]
        x_env = np.abs(hilbert(x))
        freqs = fftfreq(len(x), 1 / fs)
        peaks, _ = scipy.signal.find_peaks(x_env, height=1.5 * np.max(x_env))
        for k in range(1, 4):
            for n in range(-2, 3):
                evidence["IR"] += np.sum(np.abs(x_env[peaks] - 2.5 * np.max(x_env)) < 0.02 * np.max(x_env))
        freqs = fftfreq(len(x), 1 / fs)
        sidebands = []
        for n in range(-2, 3):
            sidebands.append(ff["fr"] + n * ff["fr"])
        for peak in peaks:
            for sideband in sidebands:
                if abs(freqs[peak] - sideband) < 0.02 * ff["fr"]:
                    evidence["IR"] += 1

    if "R3" in ff and ff["R3"]:
        r3 = ff["R3"]
        x_ces = np.log(np.abs(np.fft.fft(x)))
        freqs = np.fft.fftfreq(len(x), 1 / fs)
        peaks, _ = scipy.signal.find_peaks(x_ces, height=1.5 * np.max(x_ces))
        for k in range(1, 4):
            for n in range(-2, 3):
                evidence["B"] += np.sum(np.abs(x_ces[peaks] - 2.5 * np.max(x_ces)) < 0.02 * np.max(x_ces))
        freqs = np.fft.fftfreq(len(x), 1 / fs)
        sidebands = []
        for n in range(-2, 3):
            sidebands.append(ff["FTF"] + n * ff["FTF"])
        for peak in peaks:
            for sideband in sidebands:
                if abs(freqs[peak] - sideband) < 0.02 * ff["FTF"]:
                    evidence["B"] += 1

    if "R4" in ff and ff["R4"]:
        r4 = ff["R4"]
        x_env = np.abs(hilbert(x))
        freqs = fftfreq(len(x), 1 / fs)
        peaks, _ = scipy.signal.find_peaks(x_env, height=1.5 * np.max(x_env))
        for n in range(-2, 3):
            evidence["OR"] += np.sum(np.abs(x_env[peaks] - 2.5 * np.max(x_env)) < 0.02 * np.max(x_env))
        freqs = fftfreq(len(x), 1 / fs)
        sidebands = []
        for n in range(-2, 3):
            sidebands.append(ff["BPFI"] + n * ff["BPFI"])
        for peak in peaks:
            for sideband in sidebands:
                if abs(freqs[peak] - sideband) < 0.02 * ff["BPFI"]:
                    evidence["OR"] += 1

    if "R5" in ff and ff["R5"]:
        r5 = ff["R5"]
        x_env = np.abs(hilbert(x))
        freqs = fftfreq(len(x), 1 / fs)
        peaks, _ = scipy.signal.find_peaks(x_env, height=1.5 * np.max(x_env))
        for n in range(-2, 3):
            evidence["IR"] += np.sum(np.abs(x_env[peaks] - 2.5 * np.max(x_env)) < 0.02 * np.max(x_env))
        freqs = fftfreq(len(x), 1 / fs)
        sidebands = []
        for n in range(-2, 3):
            sidebands.append(ff["BPFO"] + n * ff["BPFO"])
        for peak in peaks:
            for sideband in sidebands:
                if abs(freqs[peak] - sideband) < 0.02 * ff["BPFO"]:
                    evidence["IR"] += 1

    return evidence
