import numpy as np
import scipy.signal
import math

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
    # Compute envelope spectrum
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    f, P_env = scipy.signal.welch(envelope, fs, nperseg=len(x)//4, noverlap=0, window='hann', return_onesided=True)

    # Compute spectrum
    f, P = scipy.signal.welch(x, fs, nperseg=len(x)//4, noverlap=0, window='hann', return_onesided=True)

    # Compute time-domain statistics
    mean_abs_x = np.mean(np.abs(x))
    std_x = np.std(x)
    peak_factor = np.max(np.abs(x)) / mean_abs_x if mean_abs_x > 0 else 0.0
    kurtosis = scipy.stats.kurtosis(x, fisher=False)

    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    tolerance = 0.02 * BPFO
    score_OR = 0.0
    for k in range(1, 4):
        f_kBPFO = k * BPFO
        idx_kBPFO = np.argmin(np.abs(f - f_kBPFO))
        idx_sidebands = np.argmin(np.abs(f - (f_kBPFO - fr)), axis=0), np.argmin(np.abs(f - (f_kBPFO + fr)), axis=0)
        baseline = np.mean([P_env[idx_sidebands[0]], P_env[idx_sidebands[1]]]) if idx_sidebands[0] < len(P_env) and idx_sidebands[1] < len(P_env) else 0.0
        if idx_kBPFO < len(P_env) and P_env[idx_kBPFO] > baseline:
            score_OR += (P_env[idx_kBPFO] - baseline) / (baseline + 1e-6)

    # rule R2
    BPFI = ff["BPFI"]
    tolerance = 0.02 * BPFI
    score_IR = 0.0
    for k in range(1, 4):
        f_kBPFI = k * BPFI
        idx_kBPFI = np.argmin(np.abs(f - f_kBPFI))
        idx_sidebands = np.argmin(np.abs(f - (f_kBPFI - fr)), axis=0), np.argmin(np.abs(f - (f_kBPFI + fr)), axis=0)
        baseline = np.mean([P_env[idx_sidebands[0]], P_env[idx_sidebands[1]]]) if idx_sidebands[0] < len(P_env) and idx_sidebands[1] < len(P_env) else 0.0
        if idx_kBPFI < len(P_env) and P_env[idx_kBPFI] > baseline:
            score_IR += (P_env[idx_kBPFI] - baseline) / (baseline + 1e-6)

    # rule R3
    BSF = ff["BSF"]
    tolerance = 0.02 * BSF
    score_B = 0.0
    for k in range(1, 4):
        f_kBSF = k * BSF
        idx_kBSF = np.argmin(np.abs(f - f_kBSF))
        idx_sidebands = np.argmin(np.abs(f - (f_kBSF - fr)), axis=0), np.argmin(np.abs(f - (f_kBSF + fr)), axis=0)
        baseline = np.mean([P[idx_sidebands[0]], P[idx_sidebands[1]]]) if idx_sidebands[0] < len(P) and idx_sidebands[1] < len(P) else 0.0
        if idx_kBSF < len(P) and P[idx_kBSF] > baseline:
            score_B += (P[idx_kBSF] - baseline) / (baseline + 1e-6)

    return {"OR": score_OR, "IR": score_IR, "B": score_B}
