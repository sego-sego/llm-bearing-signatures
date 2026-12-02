import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing: Filter signal
    nyquist = 0.5 * fs
    cutoff = 5000 / nyquist  # Assuming a cutoff of 5000 Hz for high-frequency noise removal
    b, a = butter(4, cutoff, btype='low', analog=False)
    x_filtered = filtfilt(b, a, x)
    
    # rule preprocessing: Compute envelope spectrum
    analytic_signal = hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(rfft(envelope))
    freqs = rfftfreq(len(x), 1/fs)
    
    # rule preprocessing: Compute power spectrum
    power_spectrum = np.abs(rfft(x_filtered))
    
    def get_bin(freq):
        return int(round(freq * len(x) / fs))
    
    def get_tolerance(freq, tol_percent):
        return int(round(freq * len(x) * tol_percent / (100 * fs)))
    
    def score_fault(base_freq, evidence_freqs, domain_spectrum, condition_func):
        base_bin = get_bin(base_freq)
        evidence_bins = [get_bin(f) for f in evidence_freqs]
        tol = get_tolerance(base_freq, 5)
        fr = ff["fr"]
        fr_harmonics = [get_bin(k * fr) for k in range(1, int(fs / (2 * fr)) + 1)]
        non_evidence_indices = [i for i in range(len(domain_spectrum)) if i not in evidence_bins and all(abs(i - h) > tol for h in fr_harmonics)]
        avg_amp = np.mean(domain_spectrum[non_evidence_indices]) if non_evidence_indices else 0
        return condition_func(domain_spectrum, evidence_bins, avg_amp)
    
    def condition_R1_R3_R5(domain_spectrum, evidence_bins, avg_amp):
        return domain_spectrum[evidence_bins[0]] / (avg_amp + 1e-6) if avg_amp > 0 else 0
    
    def condition_R2_R4(domain_spectrum, evidence_bins, avg_amp):
        noise_floor = np.std(domain_spectrum[:get_bin(100)])  # Assuming noise floor is below 100 Hz
        return np.mean(domain_spectrum[evidence_bins]) / (noise_floor + 1e-6)
    
    def condition_R6(domain_spectrum, evidence_bins, avg_amp):
        return domain_spectrum[evidence_bins[1]] / (domain_spectrum[evidence_bins[0]] + 1e-6)
    
    OR_score_R1 = score_fault(ff["BPFO"], [ff["BPFO"], 2*ff["BPFO"]], envelope_spectrum, condition_R1_R3_R5)
    IR_score_R3 = score_fault(ff["BPFI"], [ff["BPFI"], 2*ff["BPFI"]], envelope_spectrum, condition_R1_R3_R5)
    B_score_R5 = score_fault(ff["BSF"], [ff["BSF"], 2*ff["BSF"]], envelope_spectrum, condition_R1_R3_R5)
    
    OR_sidebands = [ff["fr"] + ff["BPFO"], ff["fr"] - ff["BPFO"], ff["fr"] + 2*ff["BPFO"], ff["fr"] - 2*ff["BPFO"]]
    IR_sidebands = [ff["fr"] + ff["BPFI"], ff["fr"] - ff["BPFI"], ff["fr"] + 2*ff["BPFI"], ff["fr"] - 2*ff["BPFI"]]
    
    OR_score_R2 = score_fault(ff["BPFO"], OR_sidebands, power_spectrum, condition_R2_R4)
    IR_score_R4 = score_fault(ff["BPFI"], IR_sidebands, power_spectrum, condition_R2_R4)
    B_score_R6 = score_fault(ff["BSF"], [ff["BSF"], 2*ff["BSF"]], envelope_spectrum, condition_R6)
    
    OR_score = OR_score_R1 + OR_score_R2
    IR_score = IR_score_R3 + IR_score_R4
    B_score = B_score_R5 + B_score_R6
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
