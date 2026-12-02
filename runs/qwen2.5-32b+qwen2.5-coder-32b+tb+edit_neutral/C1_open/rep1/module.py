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
    # rule preprocessing: Generate the envelope spectrum using the Hilbert transform
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # rule R1: evidence harmonics k*BPFO, k=1..3; modulation sidebands spaced by fr
    score_OR = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02) + \
               tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2: evidence harmonics k*BPFI, k=1..3; modulation sidebands spaced by fr
    score_IR = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02) + \
               tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3: evidence harmonics k*BSF, k=1..3 and 2*BSF; modulation sidebands spaced by FTF
    snr_2BSF, _ = tb.line_snr(f_env, S_env, 2 * ff["BSF"], tol=0.02, bg_hz=8.0)
    score_B = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02) + \
              snr_2BSF + \
              tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}
