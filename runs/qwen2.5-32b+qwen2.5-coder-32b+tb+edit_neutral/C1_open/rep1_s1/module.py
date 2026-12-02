import numpy as np
import scipy.signal
import scipy.fft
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
    # rule preprocessing
    # Step 1: Demodulate using a high-frequency resonance (use bandpass filtering around a typical resonance)
    x_demod = tb.bandpass(x, fs, 1000, 5000)  # Assuming a resonance around 3000 Hz

    # Step 2: Generate the envelope spectrum using the Hilbert transform
    f_env, S_env = tb.envelope_spectrum(x_demod, fs, prewhiten=True)

    # Step 3: Apply spectral kurtosis to identify appropriate frequency bands for demodulation
    lo_kurt, hi_kurt, sk = tb.kurtogram_band(x_demod, fs, max_level=5, min_width=10.0)

    # rule R1
    # Fault: OR, Base frequency: BPFO, Domain: envelope_spectrum, Evidence: harmonics k*BPFO, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    snr_or_harmonics = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    snr_or_sidebands = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_or = snr_or_harmonics + snr_or_sidebands  # rule R1

    # rule R2
    # Fault: IR, Base frequency: BPFI, Domain: envelope_spectrum, Evidence: harmonics k*BPFI, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    snr_ir_harmonics = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    snr_ir_sidebands = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_ir = snr_ir_harmonics + snr_ir_sidebands  # rule R2

    # rule R3
    # Fault: B, Base frequency: BSF, Domain: envelope_spectrum, Evidence: harmonics k*BSF, k=1..3 and 2*BSF, Modulation: sidebands spaced by FTF, Tolerance: +-2%
    snr_b_harmonics = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    snr_b_double_harmonic = tb.line_snr(f_env, S_env, 2 * ff["BSF"], tol=0.02, bg_hz=8.0)[0]
    snr_b_sidebands = tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_b = snr_b_harmonics + snr_b_double_harmonic + snr_b_sidebands  # rule R3

    return {"OR": score_or, "IR": score_ir, "B": score_b}
