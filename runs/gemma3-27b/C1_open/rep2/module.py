import numpy as np
import scipy.signal as signal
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
    N = len(x)
    # rule preprocessing: resample to constant angular increments (not implemented as it is not necessary)
    # rule preprocessing: bandpass filter (4-10 kHz)
    b, a = signal.butter(4, [4000/fs, 10000/fs], btype='band')  # Normalize by fs
    x_filtered = signal.filtfilt(b, a, x)

    # rule preprocessing: calculate the envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    N_env = len(envelope)
    f_env, X_env = fft.fft(envelope, N_env), fft.fftfreq(N_env, 1/fs)
    X_env = np.abs(X_env)

    # Helper function to find peak amplitude within a tolerance
    def find_peak_amplitude(freq, f_env, X_env, fs, tolerance=0.02):
        bin_index = int(freq * N_env / fs)
        bin_index = max(0, min(bin_index, N_env - 1))  # Keep index within bounds
        lower_bound = freq * (1 - tolerance)
        upper_bound = freq * (1 + tolerance)
        lower_bin = int(lower_bound * N_env / fs)
        upper_bin = int(upper_bound * N_env / fs)
        lower_bin = max(0, min(lower_bin, N_env - 1))
        upper_bin = max(0, min(upper_bin, N_env - 1))
        return np.max(X_env[lower_bin:upper_bin+1])

    # rule R1: OR
    bpfo = ff["BPFO"]
    bpfo_amp = find_peak_amplitude(bpfo, f_env, X_env, fs)
    harmonic_amps = [find_peak_amplitude(n * bpfo, f_env, X_env, fs) for n in range(2, 6)]
    or_score = bpfo_amp + sum(harmonic_amps)  # Sum of amplitudes

    # rule R2: IR
    bpfi = ff["BPFI"]
    bpfi_amp = find_peak_amplitude(bpfi, f_env, X_env, fs)
    harmonic_amps = [find_peak_amplitude(n * bpfi, f_env, X_env, fs) for n in range(2, 6)]
    ir_score = bpfi_amp + sum(harmonic_amps)

    # rule R3: B
    bsf = ff["BSF"]
    bsf_amp = find_peak_amplitude(bsf, f_env, X_env, fs)
    harmonic_amps = [find_peak_amplitude(n * bsf, f_env, X_env, fs) for n in range(2, 6)]
    b_score = bsf_amp + sum(harmonic_amps)

    # rule R4: B (2*BSF)
    two_bsf_amp = find_peak_amplitude(2 * bsf, f_env, X_env, fs)
    b_score += two_bsf_amp

    return {"OR": or_score, "IR": ir_score, "B": b_score}
