import numpy as np
import scipy.signal as spsig
import math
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
    
    # rule preprocessing: Filter signal
    x_filtered = tb.bandpass(x, fs, 0, fs/2)
    
    # rule preprocessing: Compute envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule R1: 1x BPFO and harmonics up to 5x BPFO in envelope spectrum
    OR_score_1 = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=5, tol=0.02, bg_hz=8.0) * 3
    
    # rule R2: Sidebands at fr +/- k*BPFO, k=1,2 in spectrum
    f_spec, S_spec = tb.spectrum(x_filtered, fs)
    OR_score_2 = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFO"], n_harm=2, tol_hz=0.02*ff["BPFO"], bg_hz=4.0) * 2
    
    # rule R3: 1x BPFI and harmonics up to 5x BPFI in envelope spectrum
    IR_score_1 = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=5, tol=0.02, bg_hz=8.0) * 3
    
    # rule R4: Sidebands at fr +/- k*BPFI, k=1,2 in spectrum
    IR_score_2 = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFI"], n_harm=2, tol_hz=0.02*ff["BPFI"], bg_hz=4.0) * 2
    
    # rule R5: 1x BSF and harmonics up to 5x BSF in envelope spectrum
    B_score_1 = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=5, tol=0.02, bg_hz=8.0) * 3
    
    # rule R6: 2x BSF in spectrum
    B_score_2 = tb.line_snr(f_spec, S_spec, 2*ff["BSF"], tol=0.02, bg_hz=8.0)[0] * 2  # Extract the ratio from the tuple
    
    # Combine scores for each fault type
    OR_score = max(OR_score_1, OR_score_2)
    IR_score = max(IR_score_1, IR_score_2)
    B_score = max(B_score_1, B_score_2)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
