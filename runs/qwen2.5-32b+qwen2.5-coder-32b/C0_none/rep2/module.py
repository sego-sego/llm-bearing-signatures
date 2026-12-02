import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing: Apply band-pass filter around BPFO, BPFI, BSF
    nyquist = 0.5 * fs
    bpf = {
        "BPFO": (ff["BPFO"] - 5, ff["BPFO"] + 5),
        "BPFI": (ff["BPFI"] - 5, ff["BPFI"] + 5),
        "BSF": (ff["BSF"] - 5, ff["BSF"] + 5)
    }
    
    filtered = {}
    for key, (low, high) in bpf.items():
        low /= nyquist
        high /= nyquist
        b, a = butter(4, [low, high], btype='band')
        filtered[key] = filtfilt(b, a, x)
    
    # rule preprocessing: Compute envelope spectrum
    envelopes = {key: np.abs(hilbert(sig)) for key, sig in filtered.items()}
    envelope_spectra = {key: rfft(env) for key, env in envelopes.items()}
    freqs = rfftfreq(len(x), 1/fs)
    
    # rule preprocessing: Compute time-domain statistics
    kurtosis = {key: np.mean(np.power(sig, 4)) / np.power(np.mean(np.power(sig, 2)), 2) - 3 for key, sig in filtered.items()}
    
    # rule R1: Outer Race fault
    OR_score = 0
    base_freq = ff["BPFO"]
    tolerance = 0.02 * base_freq
    for k in range(1, 4):
        f_target = k * base_freq
        f_lower = f_target * (1 - tolerance)
        f_upper = f_target * (1 + tolerance)
        idx_lower = np.searchsorted(freqs, f_lower)
        idx_upper = np.searchsorted(freqs, f_upper)
        if idx_lower < len(envelope_spectra["BPFO"]) and idx_upper < len(envelope_spectra["BPFO"]):
            harmonics = envelope_spectra["BPFO"][idx_lower:idx_upper]
            sidebands = [harmonics]
            for sideband_freq in [-ff["fr"], ff["fr"]]:
                sideband_idx_lower = np.searchsorted(freqs, f_lower + sideband_freq)
                sideband_idx_upper = np.searchsorted(freqs, f_upper + sideband_freq)
                if sideband_idx_lower < len(envelope_spectra["BPFO"]) and sideband_idx_upper < len(envelope_spectra["BPFO"]):
                    sidebands.append(envelope_spectra["BPFO"][sideband_idx_lower:sideband_idx_upper])
            if len(sidebands) > 0:
                max_sidebands = np.max(np.array(sidebands), axis=0)
                OR_score += np.sum(max_sidebands)  # rule R1: Sum of max sidebands
    
    # rule R2: Inner Race fault
    IR_score = 0
    base_freq = ff["BPFI"]
    tolerance = 0.02 * base_freq
    for k in range(1, 4):
        f_target = k * base_freq
        f_lower = f_target * (1 - tolerance)
        f_upper = f_target * (1 + tolerance)
        idx_lower = np.searchsorted(freqs, f_lower)
        idx_upper = np.searchsorted(freqs, f_upper)
        if idx_lower < len(filtered["BPFI"]) and idx_upper < len(filtered["BPFI"]):
            harmonics = np.abs(rfft(filtered["BPFI"][idx_lower:idx_upper]))
            sidebands = [harmonics]
            for sideband_freq in [-ff["fr"], ff["fr"]]:
                sideband_idx_lower = np.searchsorted(freqs, f_lower + sideband_freq)
                sideband_idx_upper = np.searchsorted(freqs, f_upper + sideband_freq)
                if sideband_idx_lower < len(filtered["BPFI"]) and sideband_idx_upper < len(filtered["BPFI"]):
                    sidebands.append(np.abs(rfft(filtered["BPFI"][sideband_idx_lower:sideband_idx_upper])))
            if len(sidebands) > 0:
                max_sidebands = np.max(np.array(sidebands), axis=0)
                IR_score += np.sum(max_sidebands)  # rule R2: Sum of max sidebands
    
    # rule R3: Ball fault
    B_score = 0
    base_freq = ff["BSF"]
    tolerance = 0.02 * base_freq
    for k in range(1, 3):
        f_target = k * base_freq
        f_lower = f_target * (1 - tolerance)
        f_upper = f_target * (1 + tolerance)
        idx_lower = np.searchsorted(freqs, f_lower)
        idx_upper = np.searchsorted(freqs, f_upper)
        if idx_lower < len(filtered["BSF"]) and idx_upper < len(filtered["BSF"]):
            harmonics = np.abs(rfft(filtered["BSF"][idx_lower:idx_upper]))
            sidebands = [harmonics]
            for sideband_freq in [-ff["FTF"], ff["FTF"]]:
                sideband_idx_lower = np.searchsorted(freqs, f_lower + sideband_freq)
                sideband_idx_upper = np.searchsorted(freqs, f_upper + sideband_freq)
                if sideband_idx_lower < len(filtered["BSF"]) and sideband_idx_upper < len(filtered["BSF"]):
                    sidebands.append(np.abs(rfft(filtered["BSF"][sideband_idx_lower:sideband_idx_upper])))
            if len(sidebands) > 0:
                max_sidebands = np.max(np.array(sidebands), axis=0)
                B_score += np.sum(max_sidebands)  # rule R3: Sum of max sidebands
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
