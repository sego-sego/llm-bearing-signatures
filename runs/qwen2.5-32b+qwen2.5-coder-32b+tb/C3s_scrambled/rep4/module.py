import numpy as np
import scipy.fft as fft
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
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)
    f_spec, S_spec = tb.spectrum(x, fs)

    # rule R1
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02*ff["BPFO"])
    OR_score = OR_harmonic_snr + OR_sideband_snr if np.isfinite(OR_harmonic_snr) and np.isfinite(OR_sideband_snr) else 0.0
    # rule R2
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02*ff["BPFI"])
    IR_score = IR_harmonic_snr + IR_sideband_snr if np.isfinite(IR_harmonic_snr) and np.isfinite(IR_sideband_snr) else 0.0
    # rule R3
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)
    B_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["fr"], tol_hz=0.02*ff["BSF"])
    B_score = B_harmonic_snr + B_sideband_snr if np.isfinite(B_harmonic_snr) and np.isfinite(B_sideband_snr) else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
