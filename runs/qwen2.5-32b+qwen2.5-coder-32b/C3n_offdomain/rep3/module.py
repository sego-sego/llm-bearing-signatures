import numpy as np
import scipy.signal as signal
import scipy.fft as fft

def score_segment(x, fs, ff):
    # rule preprocessing
    # Compute the envelope spectrum
    analytic_signal = signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft.fft(envelope))
    
    # Compute the cepstrum
    cepstrum = np.abs(fft.ifft(np.log(np.abs(fft.fft(x)))))
    
    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    freqs = fft.fftfreq(len(x), 1/fs)
    bpfo_idx = np.argmin(np.abs(freqs - BPFO))
    fr_idx = np.argmin(np.abs(freqs - fr))
    or_score = 0.0
    for k in range(1, 4):
        k_bpfo_idx = bpfo_idx * k
        if k_bpfo_idx < len(x) // 2:
            tolerance_idx = int(0.02 * fr_idx)
            harmonic_energy = np.sum(envelope_spectrum[k_bpfo_idx-tolerance_idx:k_bpfo_idx+tolerance_idx+1])
            sidebands_energy = np.sum([envelope_spectrum[k_bpfo_idx-tolerance_idx+k*fr_idx:k_bpfo_idx+tolerance_idx+1+k*fr_idx] for k in range(-1, 2)])
            or_score += harmonic_energy / (sidebands_energy + 1e-10)  # guard against zero division
    
    # rule R2
    BPFI = ff["BPFI"]
    bpfi_idx = np.argmin(np.abs(freqs - BPFI))
    ir_score = 0.0
    for k in range(1, 4):
        k_bpfi_idx = bpfi_idx * k
        if k_bpfi_idx < len(x) // 2:
            tolerance_idx = int(0.02 * fr_idx)
            harmonic_energy = np.sum(envelope_spectrum[k_bpfi_idx-tolerance_idx:k_bpfi_idx+tolerance_idx+1])
            sidebands_energy = np.sum([envelope_spectrum[k_bpfi_idx-tolerance_idx+k*fr_idx:k_bpfi_idx+tolerance_idx+1+k*fr_idx] for k in range(-1, 2)])
            ir_score += harmonic_energy / (sidebands_energy + 1e-10)  # guard against zero division
    
    # rule R3
    BSF = ff["BSF"]
    bsf_idx = np.argmin(np.abs(freqs - BSF))
    b_score = 0.0
    for k in range(1, 4):
        k_bsf_idx = bsf_idx * k
        if k_bsf_idx < len(x) // 2:
            tolerance_idx = int(0.02 * fr_idx)
            harmonic_energy = np.sum(envelope_spectrum[k_bsf_idx-tolerance_idx:k_bsf_idx+tolerance_idx+1])
            sidebands_energy = np.sum([envelope_spectrum[k_bsf_idx-tolerance_idx+k*fr_idx:k_bsf_idx+tolerance_idx+1+k*fr_idx] for k in range(-1, 2)])
            b_score += harmonic_energy / (sidebands_energy + 1e-10)  # guard against zero division
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}
