import numpy as np
import scipy.signal as signal
import scipy.stats as stats
import scipy.fft as fft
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
    # Preprocessing: Bandpass filter (400-8000 Hz)
    sos = signal.butter(10, [400/fs, 8000/fs], btype='band', output='sos') # Normalize by fs
    x_filtered = signal.sosfilt(sos, x)
    # Preprocessing: RMS calculation
    rms = math.sqrt(np.mean(x_filtered**2)) # Baseline RMS level
    if rms == 0:
        rms = 1e-6 # Guard against zero RMS

    # Compute envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    N = len(envelope)
    spectrum = fft.fft(envelope) # Corrected: fft.fft returns a single array
    freqs = fft.fftfreq(N, 1/fs)
    
    # Helper function to find peak amplitude near a frequency
    def find_peak_amplitude(freq, freqs, spectrum, tolerance=0.02):
        bin_index = int(freq / (fs / N))
        start_bin = max(0, bin_index - int(tolerance * N / fs))
        end_bin = min(N, bin_index + int(tolerance * N / fs) + 1)
        return np.max(np.abs(spectrum[start_bin:end_bin]))

    # Rule R1: OR - BPFO harmonics
    or_score = 0
    for h in [1, 2, 3]:
        amp = find_peak_amplitude(ff["BPFO"] * h, freqs, spectrum)
        if amp > 3 * rms * (1 + 0.02): # Tolerance
            or_score += 1
    # Rule R2: IR - BPFI harmonics
    ir_score = 0
    for h in [1, 2, 3]:
        amp = find_peak_amplitude(ff["BPFI"] * h, freqs, spectrum)
        if amp > 3 * rms * (1 + 0.02): # Tolerance
            ir_score += 1
    # Rule R3: B - BSF harmonics
    b_score = 0
    for h in [1, 2, 3, 4]:
        amp = find_peak_amplitude(ff["BSF"] * h, freqs, spectrum)
        if amp > 3 * rms * (1 + 0.02): # Tolerance
            b_score += 1

    # Compute spectrum for sideband analysis
    N = len(x_filtered)
    spectrum = fft.fft(x_filtered) # Corrected: fft.fft returns a single array
    freqs = fft.fftfreq(N, 1/fs)
    
    # Rule R4: OR - Sidebands at fr +/- BPFO
    or_score += 0
    amp1 = find_peak_amplitude(ff["fr"] + ff["BPFO"], freqs, spectrum)
    amp2 = find_peak_amplitude(ff["fr"] - ff["BPFO"], freqs, spectrum)
    if amp1 > 2 * rms * (1 + 0.02) or amp2 > 2 * rms * (1 + 0.02):
        or_score += 1

    # Rule R5: IR - Sidebands at fr +/- BPFI
    ir_score += 0
    amp1 = find_peak_amplitude(ff["fr"] + ff["BPFI"], freqs, spectrum)
    amp2 = find_peak_amplitude(ff["fr"] - ff["BPFI"], freqs, spectrum)
    if amp1 > 2 * rms * (1 + 0.02) or amp2 > 2 * rms * (1 + 0.02):
        ir_score += 1
        
    return {"OR": or_score, "IR": ir_score, "B": b_score}
