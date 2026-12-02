import numpy as np
import scipy.signal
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
    # Resample the signal at constant angular increments
    # This step is conceptually required but not practically implementable without knowing the angular position.
    # We assume the signal is already effectively in the angular domain or resample to a higher rate for better resolution.
    x_resampled = scipy.signal.resample(x, len(x) * 2)
    fs_resampled = fs * 2

    # Apply band-pass filtering based on kurtosis
    lo, hi, _ = tb.kurtogram_band(x_resampled, fs_resampled)
    x_filtered = tb.bandpass(x_resampled, fs_resampled, lo, hi)

    # Perform envelope analysis
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs_resampled, prewhiten=True)

    # rule R1
    # fault: OR, base_frequency: BPFO, domain: envelope_spectrum, evidence: Harmonics k*BPFO, k=1..3
    # modulation: Sidebands spaced by fr, condition: Amplitude of harmonics is significantly higher than in healthy baseline
    # tolerance: +-2% slip, confidence: 0.9
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)

    # rule R2
    # fault: IR, base_frequency: BPFI, domain: envelope_spectrum, evidence: Harmonics k*BPFI, k=1..3
    # modulation: Sidebands spaced by fr, condition: Amplitude of harmonics is significantly higher than in healthy baseline
    # tolerance: +-2% slip, confidence: 0.9
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)

    # rule R3
    # fault: B, base_frequency: 2*BSF, domain: envelope_spectrum, evidence: Harmonics k*2*BSF, k=1..3
    # modulation: Sidebands spaced by fr, condition: Amplitude of harmonics is significantly higher than in healthy baseline
    # tolerance: +-2% slip, confidence: 0.8
    B_score = tb.harmonic_snr(f_env, S_env, 2 * ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, 2 * ff["BSF"], ff["fr"], tol_hz=1.0)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
