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
    # rule preprocessing: Perform FFT to obtain the frequency spectrum
    f, A = tb.spectrum(x, fs)
    
    # rule preprocessing: Compute the envelope spectrum
    _, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # rule preprocessing: Calculate kurtosis of the time-domain signal
    kurt = tb.kurtosis(x)
    
    # rule R1: Harmonics k*BPFO, k=1..3, sidebands spaced by fr
    snr_or = tb.sideband_snr(f, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)
    
    # rule R2: Harmonics k*BPFI, k=1..3, sidebands spaced by fr
    snr_ir = tb.sideband_snr(f, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)
    
    # rule R3: Harmonics k*BSF, k=1..2 and 2*BSF, sidebands spaced by fr
    snr_b = tb.sideband_snr(f, S_env, ff["BSF"], ff["fr"], n_harm=2, tol_hz=0.02 * ff["BSF"], bg_hz=8.0) + \
            tb.line_snr(f, S_env, 2 * ff["BSF"], tol=0.02, bg_hz=8.0)[0]
    
    return {"OR": snr_or, "IR": snr_ir, "B": snr_b}
