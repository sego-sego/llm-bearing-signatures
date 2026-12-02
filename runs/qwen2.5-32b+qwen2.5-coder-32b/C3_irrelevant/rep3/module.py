import numpy as np
import scipy.signal as signal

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
    # rule preprocessing: Compute the envelope spectrum
    analytic_signal = signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    f, P_env = signal.periodogram(envelope, fs)

    # rule preprocessing: Compute the power spectrum
    f, P_pow = signal.periodogram(x, fs)

    def score_fault(base_freq, harmonics, sideband_freq, spectrum, f):
        score = 0.0
        base_index = int(np.round(base_freq / (f[1] - f[0])))
        sideband_index = int(np.round(sideband_freq / (f[1] - f[0])))
        tolerance_index = int(np.round(0.02 * base_freq / (f[1] - f[0])))

        for k in harmonics:
            main_freq_index = k * base_index
            if 0 <= main_freq_index < len(spectrum):
                main_peak = spectrum[main_freq_index]
                # rule tolerance: +-2% slip
                for sb in [-1, 1]:
                    sideband_peak = 0.0
                    for i in range(-tolerance_index, tolerance_index + 1):
                        sb_index = main_freq_index + sb * sideband_index + i
                        if 0 <= sb_index < len(spectrum):
                            sideband_peak = max(sideband_peak, spectrum[sb_index])
                    score += main_peak + sideband_peak
        return score

    # rule R1: Outer Race fault
    OR_score = score_fault(ff["BPFO"], [1, 2, 3], ff["fr"], P_env, f)

    # rule R2: Inner Race fault
    IR_score = score_fault(ff["BPFI"], [1, 2, 3], ff["fr"], P_env, f)

    # rule R3: Ball fault
    B_score = score_fault(ff["BSF"], [1, 2, 3], ff["fr"], P_env, f)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
