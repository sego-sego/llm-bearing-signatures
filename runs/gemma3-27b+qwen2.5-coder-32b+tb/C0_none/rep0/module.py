import numpy as np
import scipy.signal as signal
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
    x_filtered = tb.bandpass(x, fs, 10, fs/2 - 10)  # rule 1
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule 2
    f_spec, S_spec = tb.spectrum(x_filtered, fs)  # rule 3
    c = tb.cepstrum(x_filtered)[1]  # rule 4

    # rule R1
    amp_BPFO, _ = tb.line_amplitude(f_env, S_env, ff["BPFO"], tol=0.02)
    avg_baseline_env = np.mean(S_env[(f_env >= 0.8 * ff["BPFO"]) & (f_env <= 1.2 * ff["BPFO"])])
    score_OR_harmonics = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02, bg_hz=8.0) if avg_baseline_env > 0 else 0
    score_OR = score_OR_harmonics if amp_BPFO >= 3 * avg_baseline_env else 0

    # rule R2
    sidebands_OR = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFO"], tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)
    score_OR_sidebands = sidebands_OR if sidebands_OR > 0 else 0

    # rule R3
    amp_BPFI, _ = tb.line_amplitude(f_env, S_env, ff["BPFI"], tol=0.02)
    avg_baseline_env_BPFI = np.mean(S_env[(f_env >= 0.8 * ff["BPFI"]) & (f_env <= 1.2 * ff["BPFI"])])
    score_IR_harmonics = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02, bg_hz=8.0) if avg_baseline_env_BPFI > 0 else 0
    score_IR = score_IR_harmonics if amp_BPFI >= 3 * avg_baseline_env_BPFI else 0

    # rule R4
    sidebands_IR = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFI"], tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)
    score_IR_sidebands = sidebands_IR if sidebands_IR > 0 else 0

    # rule R5
    amp_BSF, _ = tb.line_amplitude(f_env, S_env, ff["BSF"], tol=0.02)
    avg_baseline_env_BSF = np.mean(S_env[(f_env >= 0.8 * ff["BSF"]) & (f_env <= 1.2 * ff["BSF"])])
    score_B_harmonics = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02, bg_hz=8.0) if avg_baseline_env_BSF > 0 else 0
    score_B = score_B_harmonics if amp_BSF >= 3 * avg_baseline_env_BSF else 0

    # rule R6
    amp_2BSF, _ = tb.line_amplitude(f_spec, S_spec, 2 * ff["BSF"], tol=0.02)
    avg_baseline_spec_2BSF = np.mean(S_spec[(f_spec >= 0.8 * 2 * ff["BSF"]) & (f_spec <= 1.2 * 2 * ff["BSF"])])
    score_B_2BSF = (amp_2BSF / avg_baseline_spec_2BSF) if avg_baseline_spec_2BSF > 0 else 0
    score_B_2BSF = score_B_2BSF if score_B_2BSF >= 2 else 0

    return {"OR": score_OR + score_OR_sidebands, "IR": score_IR + score_IR_sidebands, "B": score_B + score_B_2BSF}
