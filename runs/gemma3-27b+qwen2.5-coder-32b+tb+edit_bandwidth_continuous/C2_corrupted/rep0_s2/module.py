import numpy as np
import scipy.signal
import dsp_toolbox as tb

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
    # (Not implemented as it requires additional information about angular position)
    
    # Demodulate high-frequency resonance
    # Compute envelope spectrum
    # Constraint on the demodulation band
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    band_width = 3 * max_env_freq
    f, S_env = tb.envelope_spectrum(x, fs, band=(ff["fr"], ff["fr"] + band_width), prewhiten=True)
    
    # rule R1
    # Presence of significant peaks at BPFO and its harmonics (up to 5th)
    # Sidebands spaced by shaft rotation frequency (fr)
    # Amplitude of BPFO harmonic exceeding 3x baseline RMS amplitude of the envelope spectrum
    bpfo_snr = tb.harmonic_snr(f, S_env, ff["BPFO"], n_harm=5, tol=0.02, bg_hz=8.0)
    OR_score = bpfo_snr
    
    # rule R2
    # Presence of significant peaks at BPFI and its harmonics (up to 5th)
    # Sidebands spaced by shaft rotation frequency (fr)
    # Amplitude of BPFI harmonic exceeding 3x baseline RMS amplitude of the envelope spectrum
    bpfi_snr = tb.harmonic_snr(f, S_env, ff["BPFI"], n_harm=5, tol=0.02, bg_hz=8.0)
    IR_score = bpfi_snr
    
    # rule R3
    # Presence of peaks at BSF and its harmonics (up to 4th). Potential amplitude modulation by FTF.
    # Sidebands spaced by FTF
    # Amplitude of BSF harmonic exceeding 2.5x baseline RMS amplitude of the envelope spectrum
    bsf_snr = tb.harmonic_snr(f, S_env, ff["BSF"], n_harm=4, tol=0.02, bg_hz=8.0)
    B_score = bsf_snr
    
    # rule R4
    # Presence of sidebands around harmonics of the shaft frequency (fr) spaced by BPFO
    # Sideband amplitudes exceeding 2x baseline noise floor
    f, S = tb.spectrum(x, fs)
    sidebands_snr = tb.sideband_snr(f, S, ff["fr"], ff["BPFO"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    OR_score += sidebands_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
