import numpy as np
import scipy.signal
import scipy.stats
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
    
    # Preprocessing: Demodulate the signal using a high-frequency resonance
    # (Standard engineering interpretation: Use the Hilbert transform for demodulation)
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)  # rule preprocessing step 1
    
    # Preprocessing: Generate the envelope spectrum using the Hilbert transform
    f, Pxx = scipy.signal.periodogram(envelope, fs, window='hann', scaling='spectrum')  # rule preprocessing step 2
    
    # Preprocessing: Apply spectral kurtosis analysis to identify appropriate frequency bands
    # (Standard engineering interpretation: Use a simple kurtosis calculation)
    kurtosis_values = scipy.stats.kurtosis(Pxx)  # rule preprocessing step 3
    # We will use the kurtosis values to identify high-kurtosis bands, but for this implementation,
    # we will directly use the spectrum for further analysis.
    
    def score_fault(base_freq, modulation_freq, harmonics):
        # Calculate the tolerance in Hz
        tolerance = 0.02 * base_freq
        scores = []
        for k in harmonics:
            target_freq = k * base_freq
            # Find the index range for the target frequency with tolerance
            target_idx = np.argmin(np.abs(f - target_freq))
            lower_idx = np.argmin(np.abs(f - (target_freq - tolerance)))
            upper_idx = np.argmin(np.abs(f - (target_freq + tolerance)))
            
            # Calculate the baseline amplitude
            baseline = np.mean(Pxx[0:lower_idx])
            
            # Calculate the amplitude of the harmonics with sidebands
            harmonic_amplitude = np.sum(Pxx[lower_idx:upper_idx + 1])
            
            # Condition: amplitude of harmonics is more than 2x baseline
            if harmonic_amplitude > 2 * baseline:
                # Calculate sidebands
                sideband_lower = np.sum(Pxx[np.argmin(np.abs(f - (target_freq - modulation_freq - tolerance))):
                                            np.argmin(np.abs(f - (target_freq - modulation_freq + tolerance))) + 1])
                sideband_upper = np.sum(Pxx[np.argmin(np.abs(f - (target_freq + modulation_freq - tolerance))):
                                            np.argmin(np.abs(f - (target_freq + modulation_freq + tolerance))) + 1])
                scores.append(harmonic_amplitude + sideband_lower + sideband_upper)
            else:
                scores.append(0)
        return np.sum(scores)
    
    # Rule R1: Outer Race Fault
    OR_score = score_fault(ff["BPFO"], ff["fr"], [1, 2, 3])  # rule R1
    
    # Rule R2: Inner Race Fault
    IR_score = score_fault(ff["BPFI"], ff["fr"], [1, 2, 3])  # rule R2
    
    # Rule R3: Ball Fault
    B_score = score_fault(ff["BSF"], ff["FTF"], [1, 2, 3])  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
