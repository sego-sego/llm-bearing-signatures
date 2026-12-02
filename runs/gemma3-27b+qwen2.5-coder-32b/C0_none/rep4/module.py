import numpy as np
import scipy.signal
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
    # Preprocessing
    # rule preprocessing
    nyquist = 0.5 * fs
    # Normalize the cutoff frequency to be between 0 and 1
    normalized_cutoff = 0.8 * nyquist / nyquist
    b, a = scipy.signal.butter(4, normalized_cutoff, btype='low', analog=False)
    x_filtered = scipy.signal.filtfilt(b, a, x)  # Filter data
    velocity = np.cumsum(x_filtered) / fs  # Calculate RMS velocity
    envelope = np.abs(scipy.signal.hilbert(velocity))  # Compute envelope spectrum
    
    # Compute FFT spectrum
    # rule preprocessing
    X = np.fft.rfft(x_filtered)
    X_env = np.fft.rfft(envelope)
    freqs = np.fft.rfftfreq(len(x_filtered), 1/fs)
    
    def calc_score(fault, base_freq, domain, harmonics, tolerance):
        # rule domain
        if domain == "envelope_spectrum":
            spec = X_env
        else:
            spec = X
        
        base_bin = int(round(base_freq / fs * len(spec) * 2))
        tol_bins = int(round(tolerance * base_bin / 100))
        
        # rule evidence
        scores = []
        for k in harmonics:
            target_bin = int(round(k * base_bin))
            if 0 <= target_bin < len(spec):
                baseline_rms = np.sqrt(np.mean(spec[max(0, base_bin - tol_bins):min(len(spec), base_bin + tol_bins)]**2))
                amplitude = np.abs(spec[target_bin])
                if baseline_rms > 0:
                    score = amplitude / baseline_rms
                else:
                    score = 0
                scores.append(score)
        
        return max(scores) if scores else 0
    
    # Rule 1: OR fault, 1x, 2x, 3x BPFO in envelope spectrum
    # rule R1
    OR_score_1 = calc_score("OR", ff["BPFO"], "envelope_spectrum", [1, 2, 3], 5)
    
    # Rule 2: OR fault, sidebands at fr +/- k*BPFO in spectrum
    # rule R2
    OR_score_2 = max(
        calc_score("OR", ff["fr"] + ff["BPFO"], "spectrum", [1, 2], 5),
        calc_score("OR", ff["fr"] - ff["BPFO"], "spectrum", [1, 2], 5)
    )
    
    # Rule 3: IR fault, 1x, 2x, 3x BPFI in envelope spectrum
    # rule R3
    IR_score_1 = calc_score("IR", ff["BPFI"], "envelope_spectrum", [1, 2, 3], 5)
    
    # Rule 4: IR fault, sidebands at fr +/- k*BPFI in spectrum
    # rule R4
    IR_score_2 = max(
        calc_score("IR", ff["fr"] + ff["BPFI"], "spectrum", [1, 2], 5),
        calc_score("IR", ff["fr"] - ff["BPFI"], "spectrum", [1, 2], 5)
    )
    
    # Rule 5: B fault, 1x, 2x, 3x BSF in envelope spectrum
    # rule R5
    B_score_1 = calc_score("B", ff["BSF"], "envelope_spectrum", [1, 2, 3], 5)
    
    # Rule 6: B fault, 2x BSF in spectrum
    # rule R6
    B_score_2 = calc_score("B", 2 * ff["BSF"], "spectrum", [1], 5)
    
    return {
        "OR": max(OR_score_1, OR_score_2),
        "IR": max(IR_score_1, IR_score_2),
        "B": max(B_score_1, B_score_2)
    }
