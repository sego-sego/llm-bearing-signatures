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
    # rule preprocessing: Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Standard engineering interpretation: Use spectral kurtosis to identify the optimal frequency band for demodulation
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    
    # rule preprocessing: Generate the envelope spectrum using the Hilbert transform
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1: Outer Race fault evidence
    # Base frequency: BPFO, Domain: envelope spectrum, Evidence: harmonics k*BPFO, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    or_harmonics_snr = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02)
    or_sidebands_snr = tb.sideband_snr(f, S, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    or_score = or_harmonics_snr + or_sidebands_snr
    
    # rule R2: Inner Race fault evidence
    # Base frequency: BPFI, Domain: envelope spectrum, Evidence: harmonics k*BPFI, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    ir_harmonics_snr = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02)
    ir_sidebands_snr = tb.sideband_snr(f, S, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    ir_score = ir_harmonics_snr + ir_sidebands_snr
    
    # rule R3: Ball fault evidence
    # Base frequency: BSF, Domain: envelope spectrum, Evidence: harmonics k*BSF, k=1..3 and 2*BSF, Modulation: sidebands spaced by FTF, Tolerance: +-2%
    b_harmonics_snr = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02)
    b_2bsf_snr, _ = tb.line_snr(f, S, 2*ff["BSF"], tol=0.02, bg_hz=8.0)
    b_sidebands_snr = tb.sideband_snr(f, S, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    b_score = b_harmonics_snr + b_2bsf_snr + b_sidebands_snr
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
