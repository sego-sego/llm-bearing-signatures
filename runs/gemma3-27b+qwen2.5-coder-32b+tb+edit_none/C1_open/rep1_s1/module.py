import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to a constant angular rate.
    # (Not implemented in this code as it requires additional information about the angular rate)
    
    # Apply a bandpass filter centered on a high-frequency resonance.
    lo = 2000  # Example low frequency for bandpass filter
    hi = 10000 # Example high frequency for bandpass filter
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)
    
    # Demodulate the filtered signal to obtain the envelope.
    envelope = tb.envelope(x_filtered, fs)
    
    # Calculate the power spectrum of the envelope.
    f, S = tb.envelope_spectrum(envelope, fs)
    
    # rule R1
    # Fault: OR, Base frequency: BPFO, Domain: envelope_spectrum
    bpfo_snr = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFO"], bg_hz=4.0)
    OR_score = bpfo_snr if bpfo_snr > 3 else 0
    
    # rule R2
    # Fault: IR, Base frequency: BPFI, Domain: envelope_spectrum
    bpfi_snr = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*ff["BPFI"], bg_hz=4.0)
    IR_score = bpfi_snr if bpfi_snr > 3 else 0
    
    # rule R3
    # Fault: B, Base frequency: BSF, Domain: envelope_spectrum
    bsf_snr = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02*ff["BSF"], bg_hz=4.0)
    B_score = bsf_snr if bsf_snr > 3 else 0
    
    # rule R4
    # Fault: OR, Base frequency: none, Domain: spectrum
    f_full, S_full = tb.spectrum(x, fs)
    kurtosis_value = tb.kurtosis(envelope)
    kurtosis_baseline = 3  # Assuming Gaussian baseline kurtosis
    OR_kurtosis_score = kurtosis_value if kurtosis_value > 1.2 * kurtosis_baseline else 0
    
    # Combine scores for OR
    OR_score = max(OR_score, OR_kurtosis_score)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
