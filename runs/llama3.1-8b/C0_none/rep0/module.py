import numpy as np
from scipy.signal import butter, lfilter, welch, csd
from scipy.fft import fftfreq
from scipy import stats

def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y

def welch_spectra(x, fs, freqs):
    freqs = np.array(freqs)
    spectra = welch(x, fs=fs, nperseg=len(x))
    freqs_welch = fftfreq(len(x), 1/fs)
    return spectra[0], freqs_welch[np.isclose(freqs_welch, freqs, atol=1)]

def csd_spectra(x, fs, freqs):
    freqs = np.array(freqs)
    spectra = csd(x, fs=fs, nperseg=len(x))
    return spectra[0], spectra[1][np.isclose(spectra[1], freqs, atol=1)]

def envelope_spectrum(x, fs, freqs):
    freqs = np.array(freqs)
    spectra, freqs = welch_spectra(x, fs, freqs)
    envelope_spectrum = np.abs(spectra) / np.abs(spectra).max()
    return envelope_spectrum

def cepstrum(x):
    return np.abs(np.fft.fft(np.abs(np.fft.fft(x)))).real

def kurtosis(x):
    return stats.kurtosis(x)

def score_segment(x, fs, ff):
    # rule "preprocessing.1"
    x = butter_lowpass_filter(x, 100, fs)
    
    # rule "preprocessing.2"
    x = x[:int(len(x) * fs)]
    
    # rule "preprocessing.3"
    x = x / np.std(x)
    
    # rule "R1"
    # rule "R2"
    # rule "R3"
    # rule "R4"
    # rule "R5"
    # rule "R6"
    # rule "R7"
    # rule "R8"
    
    scores = {"OR": 0, "IR": 0, "B": 0}
    
    # rule "R1"
    fr, BPFO, FTF, BPFI, BSF = ff.values()
    freqs = np.array([BPFO, BPFO + fr])
    spectra, freqs = welch_spectra(x, fs, freqs)
    peak_amplitude = np.max(spectra)
    if peak_amplitude > 1.2 and np.isclose(freqs[np.argmax(spectra)], BPFO, atol=0.05):
        scores["OR"] = 1
    
    # rule "R2"
    freqs = np.array([BPFI, BPFI + fr])
    spectra, freqs = welch_spectra(x, fs, freqs)
    peak_amplitude = np.max(spectra)
    if peak_amplitude > 1.2 and np.isclose(freqs[np.argmax(spectra)], BPFI, atol=0.05):
        scores["IR"] = 1
    
    # rule "R3"
    freqs = np.array([BSF, 2 * BSF, 3 * BSF])
    envelope_spectrum = envelope_spectrum(x, fs, freqs)
    healthy_mean = np.mean(envelope_spectrum)
    if np.mean(envelope_spectrum) > 1.1 * healthy_mean:
        scores["B"] = 1
    
    # rule "R4"
    freqs = np.array([BSF, 2 * BSF, 3 * BSF])
    cepstra = cepstrum(x)
    healthy_peak = np.max(cepstra)
    if np.max(cepstra) > 1.2 * healthy_peak:
        scores["B"] = 1
    
    # rule "R5"
    kurt = kurtosis(x)
    healthy_kurtosis = np.mean([kurtosis(x) for _ in range(100)])
    if kurt > 1.1 * healthy_kurtosis:
        scores["B"] = 1
    
    # rule "R6"
    freqs = np.array([FTF])
    spectra, freqs = welch_spectra(x, fs, freqs)
    peak_amplitude = np.max(spectra)
    if peak_amplitude > 1.2 and np.isclose(freqs[np.argmax(spectra)], FTF, atol=0.05):
        scores["OR"] = 1
    
    # rule "R7"
    freqs = np.array([FTF])
    spectra, freqs = welch_spectra(x, fs, freqs)
    peak_amplitude = np.max(spectra)
    if peak_amplitude > 1.2 and np.isclose(freqs[np.argmax(spectra)], FTF, atol=0.05):
        scores["IR"] = 1
    
    # rule "R8"
    freqs = np.array([2 * BSF])
    spectra, freqs = welch_spectra(x, fs, freqs)
    peak_amplitude = np.max(spectra)
    if peak_amplitude > 1.2 and np.isclose(freqs[np.argmax(spectra)], 2 * BSF, atol=0.05):
        scores["B"] = 1
    
    return scores
