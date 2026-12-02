import numpy as np
from scipy.signal import butter, filtfilt, resample
from scipy.stats import kurtosis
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
    N = len(x)
    freq_resolution = fs / N

    # Preprocessing steps
    # rule bechhoefer2009#003
    def high_pass_filter(x, fs, fc):
        nyquist = 0.5 * fs
        normal_cutoff = fc / nyquist
        b, a = butter(2, normal_cutoff, btype='high', analog=False)
        return filtfilt(b, a, x)
    
    x = high_pass_filter(x, fs, 1000)  # Apply high-pass filter

    # rule klein2011#003
    def resample_to_constant_angular_increment(x, fs, fr):
        num_rotations = int(fs / fr)
        resampled_x = np.zeros(num_rotations * N)
        for i in range(num_rotations):
            resampled_x[i * N:(i + 1) * N] = x
        return resampled_x[:N]
    
    x = resample_to_constant_angular_increment(x, fs, ff["fr"])

    # rule klein2011#003
    def remove_phase_averages(x, fs, fr):
        num_rotations = int(fs / fr)
        if num_rotations * N < len(x):
            x = x[:num_rotations * N]
        elif num_rotations * N > len(x):
            x = np.pad(x, (0, num_rotations * N - len(x)), mode='constant')
        avg = np.mean(np.reshape(x, (num_rotations, N)), axis=0)
        return x - np.tile(avg, num_rotations)[:N]
    
    x = remove_phase_averages(x, fs, ff["fr"])

    # rule peeters2016#007
    def band_pass_filter_based_on_kurtosis(x, fs, fc1, fc2):
        nyquist = 0.5 * fs
        normal_cutoff1 = fc1 / nyquist
        normal_cutoff2 = fc2 / nyquist
        b, a = butter(2, [normal_cutoff1, normal_cutoff2], btype='band', analog=False)
        return filtfilt(b, a, x)
    
    x = band_pass_filter_based_on_kurtosis(x, fs, ff["BPFO"] - 200, ff["BPFO"] + 200)

    # Rule R1
    # rule nasa_tm108491#015
    def envelope_spectrum(x, fs):
        analytic_signal = np.abs(x)  # Simplified envelope extraction
        spectrum = np.abs(fft(analytic_signal))
        return spectrum
    
    spectrum_or = envelope_spectrum(x, fs)
    bpfo_bin = int(ff["BPFO"] / freq_resolution)
    score_or = np.mean(spectrum_or[2 * bpfo_bin:3 * bpfo_bin]) / (1 + np.mean(spectrum_or[:bpfo_bin]))
    
    # Rule R2
    # rule nasa_tm108491#015
    def spectrum(x, fs):
        return np.abs(fft(x))
    
    spectrum_ir = spectrum(x, fs)
    bpfi_bin = int(ff["BPFI"] / freq_resolution)
    score_ir = np.mean(spectrum_ir[2 * bpfi_bin:3 * bpfi_bin]) / (1 + np.mean(spectrum_ir[:bpfi_bin]))
    
    # Rule R3
    # rule peeters2016#001
    def cepstrum(x):
        fft_x = fft(x)
        log_fft_x = np.log(np.abs(fft_x))
        ifft_log_fft_x = ifft(log_fft_x)
        return np.abs(ifft_log_fft_x)
    
    cepstrum_x = cepstrum(x)
    bsf_bin = int(ff["BSF"] / freq_resolution)
    score_b = kurtosis(cepstrum_x[2 * bsf_bin:3 * bsf_bin]) / (1 + kurtosis(cepstrum_x[:bsf_bin]))
    
    return {"OR": score_or, "IR": score_ir, "B": score_b}
