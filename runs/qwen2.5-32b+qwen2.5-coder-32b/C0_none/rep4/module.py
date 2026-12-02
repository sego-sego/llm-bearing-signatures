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
    # rule preprocessing
    nyquist = fs / 2
    bpf_center = (ff["BPFO"] + ff["BPFI"] + ff["BSF"] + 2 * ff["BSF"]) / 4
    bpf_width = max(ff["BPFO"], ff["BPFI"], ff["BSF"]) - min(ff["BPFO"], ff["BPFI"], ff["BSF"])
    bpf_low = max(0.1, bpf_center - bpf_width / 2)
    bpf_high = min(nyquist - 0.1, bpf_center + bpf_width / 2)
    sos = signal.butter(4, [bpf_low, bpf_high], btype='band', fs=fs, output='sos')
    x_filtered = signal.sosfilt(sos, x)
    
    analytic_signal = signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    
    # rule R1
    OR_score = 0
    for k in range(1, 4):
        f_kBPFO = k * ff["BPFO"]
        idx = int(round(f_kBPFO * len(x) / fs))
        if 0 < idx < len(x) // 2:
            OR_score += envelope[idx]
            sideband_indices = [idx + int(round(ff["fr"] * len(x) / fs)), idx - int(round(ff["fr"] * len(x) / fs))]
            for sideband_idx in sideband_indices:
                if 0 < sideband_idx < len(x) // 2:
                    OR_score += envelope[sideband_idx]
    
    # rule R2
    IR_score = 0
    for k in range(1, 4):
        f_kBPFI = k * ff["BPFI"]
        idx = int(round(f_kBPFI * len(x) / fs))
        if 0 < idx < len(x) // 2:
            IR_score += envelope[idx]
            sideband_indices = [idx + int(round(ff["fr"] * len(x) / fs)), idx - int(round(ff["fr"] * len(x) / fs))]
            for sideband_idx in sideband_indices:
                if 0 < sideband_idx < len(x) // 2:
                    IR_score += envelope[sideband_idx]
    
    # rule R3
    B_score = 0
    for k in range(1, 4):
        f_kBSF = k * ff["BSF"]
        idx = int(round(f_kBSF * len(x) / fs))
        if 0 < idx < len(x) // 2:
            B_score += np.abs(np.fft.fft(x)[idx])
            sideband_indices = [idx + int(round(ff["FTF"] * len(x) / fs)), idx - int(round(ff["FTF"] * len(x) / fs))]
            for sideband_idx in sideband_indices:
                if 0 < sideband_idx < len(x) // 2:
                    B_score += np.abs(np.fft.fft(x)[sideband_idx])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
