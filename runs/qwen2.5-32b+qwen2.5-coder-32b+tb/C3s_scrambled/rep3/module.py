import numpy as np
import scipy.signal as spsig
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
    envelope_spectrum = tb.envelope_spectrum(x, fs, prewhiten=True)
    cepstrum = tb.cepstrum(x)
    time_domain_stats = {
        'kurtosis': tb.kurtosis(x),
        'rms': tb.rms(x),
        'crest_factor': tb.crest_factor(x)
    }

    # rule R1
    BPFO_score = tb.sideband_snr(envelope_spectrum[0], envelope_spectrum[1], ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)
    BPFO_harmonics_score = tb.harmonic_snr(envelope_spectrum[0], envelope_spectrum[1], ff["BPFO"], tol=0.02)
    OR_score = BPFO_score + BPFO_harmonics_score

    # rule R2
    BPFI_score = tb.sideband_snr(envelope_spectrum[0], envelope_spectrum[1], ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)
    BPFI_harmonics_score = tb.harmonic_snr(envelope_spectrum[0], envelope_spectrum[1], ff["BPFI"], tol=0.02)
    IR_score = BPFI_score + BPFI_harmonics_score

    # rule R3
    BSF_score = tb.sideband_snr(envelope_spectrum[0], envelope_spectrum[1], ff["BSF"], ff["fr"], tol_hz=0.02 * ff["BSF"], bg_hz=4.0)
    BSF_harmonics_score = tb.harmonic_snr(envelope_spectrum[0], envelope_spectrum[1], ff["BSF"], n_harm=3, tol=0.02)
    BSF_2BSF_score = tb.line_snr(envelope_spectrum[0], envelope_spectrum[1], 2 * ff["BSF"], tol=0.02, bg_hz=8.0)
    B_score = BSF_score + BSF_harmonics_score + BSF_2BSF_score

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
