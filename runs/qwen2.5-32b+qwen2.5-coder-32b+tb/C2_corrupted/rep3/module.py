import numpy as np
import scipy.signal as sig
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
    kurt_band = tb.kurtogram_band(x, fs, max_level=5, min_width=ff["fr"])
    env_spec = tb.envelope_spectrum(x, fs, band=kurt_band, prewhiten=True)

    # rule R1
    f, S = env_spec
    or_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=int(0.02 * ff["BPFO"]), bg_hz=8.0)
    or_score = np.exp(or_score) if np.isfinite(or_score) else 0.0  # Convert log scale to linear scale

    # rule R2
    ir_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=int(0.02 * ff["BPFI"]), bg_hz=8.0)
    ir_score = np.exp(ir_score) if np.isfinite(ir_score) else 0.0  # Convert log scale to linear scale

    # rule R3
    b_score = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=int(0.02 * ff["BSF"]), bg_hz=8.0)
    b_score = np.exp(b_score) if np.isfinite(b_score) else 0.0  # Convert log scale to linear scale

    return {"OR": or_score, "IR": ir_score, "B": b_score}
