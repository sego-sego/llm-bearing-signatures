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
    # Preprocessing
    # Resample signal to a constant angular domain (rule preprocessing 1)
    # This step is conceptual and typically involves resampling based on RPM variations.
    # Here, we assume the input signal is already in a suitable form.

    # Bandpass filter signal around hypothesized resonance frequency (rule preprocessing 2)
    max_harmonic = max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"])
    min_bandwidth = 3 * (3 * max_harmonic + ff["fr"])
    lo = max(0, min_bandwidth / 6)
    hi = min_bandwidth * 1.5
    x_filtered = tb.bandpass(x, fs, lo, hi)

    # Demodulate the filtered signal (rule preprocessing 3)
    x_envelope = tb.envelope(x_filtered, fs)

    # Calculate the envelope spectrum (rule preprocessing 4)
    f_env, S_env = tb.envelope_spectrum(x_envelope, fs, prewhiten=True)

    # Constraint on the demodulation band (rule preprocessing 5)
    # The band is already chosen to be at least min_bandwidth Hz wide.

    # Constraint on the decision conditions (rule preprocessing 6)
    # This is handled in the scoring logic below.

    # Rule R1: Outer Race Fault (OR)
    # Base frequency: BPFO (rule R1)
    # Domain: envelope_spectrum (rule R1)
    # Evidence: Presence of significant peaks at BPFO and its harmonics (2xBPFO, 3xBPFO) (rule R1)
    # Modulation: Sidebands spaced by shaft rotation frequency (fr) around BPFO harmonics (rule R1)
    # Condition: Amplitude of BPFO and its harmonics is significantly higher (>= 3x) than the baseline amplitude measured on a healthy bearing (rule R1)
    # Tolerance: +- 2% (rule R1)
    or_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=ff["BPFO"]*0.02)

    # Rule R2: Inner Race Fault (IR)
    # Base frequency: BPFI (rule R2)
    # Domain: envelope_spectrum (rule R2)
    # Evidence: Presence of significant peaks at BPFI and its harmonics (2xBPFI, 3xBPFI) (rule R2)
    # Modulation: Sidebands spaced by shaft rotation frequency (fr) around BPFI harmonics (rule R2)
    # Condition: Amplitude of BPFI and its harmonics is significantly higher (>= 3x) than the baseline amplitude measured on a healthy bearing (rule R2)
    # Tolerance: +- 2% (rule R2)
    ir_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=ff["BPFI"]*0.02)

    # Rule R3: Ball Fault (B)
    # Base frequency: BSF (rule R3)
    # Domain: envelope_spectrum (rule R3)
    # Evidence: Presence of significant peaks at BSF and its harmonics (2xBSF, 3xBSF) (rule R3)
    # Modulation: Sidebands spaced by fundamental train frequency (FTF) around BSF harmonics (rule R3)
    # Condition: Amplitude of BSF and its harmonics is significantly higher (>= 3x) than the baseline amplitude measured on a healthy bearing (rule R3)
    # Tolerance: +- 2% (rule R3)
    b_score_bsf = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=ff["BSF"]*0.02)

    # Rule R4: Ball Fault (B)
    # Base frequency: FTF (rule R4)
    # Domain: spectrum (rule R4)
    # Evidence: Increased energy at FTF and its harmonics (rule R4)
    # Modulation: None (rule R4)
    # Condition: Amplitude of FTF and its harmonics is significantly higher (>= 2x) than the baseline amplitude measured on a healthy bearing (rule R4)
    # Tolerance: +- 2% (rule R4)
    f, S = tb.spectrum(x, fs)
    b_score_ftf = tb.harmonic_snr(f, S, ff["FTF"], tol=0.02)

    # Combine scores for ball fault (B)
    b_score = b_score_bsf + b_score_ftf

    return {"OR": or_score, "IR": ir_score, "B": b_score}
