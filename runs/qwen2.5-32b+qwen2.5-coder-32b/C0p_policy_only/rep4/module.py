import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # rule preprocessing
    # Compute the envelope spectrum
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    f, envelope_spectrum = scipy.signal.periodogram(envelope, fs)
    
    # Compute the power spectrum
    f, power_spectrum = scipy.signal.periodogram(x, fs)
    
    # rule R1
    BPFO = ff["BPFO"]
    bpfo_indices = np.round((BPFO * (1 + np.array([-0.02, 0.02])) * len(f) / fs)).astype(int)
    bpfo_harmonics_indices = np.round((BPFO * np.arange(1, 4)[:, None] * (1 + np.array([-0.02, 0.02])) * len(f) / fs)).astype(int)
    bpfo_scores = []
    for k in range(3):
        bpfo_peak = np.max(envelope_spectrum[bpfo_harmonics_indices[k]])
        bpfo_baseline = np.max(envelope_spectrum[bpfo_indices])
        bpfo_scores.append(bpfo_peak / max(bpfo_baseline, 1e-9) if bpfo_peak > 3 * bpfo_baseline else 0)
    OR_score = np.mean(bpfo_scores)
    
    # rule R2
    BPFI = ff["BPFI"]
    bpfi_indices = np.round((BPFI * (1 + np.array([-0.02, 0.02])) * len(f) / fs)).astype(int)
    bpfi_harmonics_indices = np.round((BPFI * np.arange(1, 4)[:, None] * (1 + np.array([-0.02, 0.02])) * len(f) / fs)).astype(int)
    bpfi_scores = []
    for k in range(3):
        bpfi_peak = np.max(envelope_spectrum[bpfi_harmonics_indices[k]])
        bpfi_baseline = np.max(envelope_spectrum[bpfi_indices])
        bpfi_scores.append(bpfi_peak / max(bpfi_baseline, 1e-9) if bpfi_peak > 3 * bpfi_baseline else 0)
    IR_score = np.mean(bpfi_scores)
    
    # rule R3
    BSF = ff["BSF"]
    FR = ff["fr"]
    bsf_indices = np.round((BSF * (1 + np.array([-0.02, 0.02])) * len(f) / fs)).astype(int)
    bsf_harmonics_indices = np.round((BSF * np.arange(1, 4)[:, None] * (1 + np.array([-0.02, 0.02])) * len(f) / fs)).astype(int)
    bsf_sidebands_indices = np.round((BSF * np.arange(1, 4)[:, None, None] + FR * np.array([-1, 1])[None, :, None] * (1 + np.array([-0.02, 0.02])[None, None, :]) * len(f) / fs)).astype(int)
    bsf_scores = []
    for k in range(3):
        bsf_peak = np.max(power_spectrum[bsf_harmonics_indices[k]])
        bsf_sidebands_peak = np.max(power_spectrum[bsf_sidebands_indices[k].flatten()])
        bsf_baseline = np.max(power_spectrum[bsf_indices])
        bsf_scores.append((bsf_peak + bsf_sidebands_peak) / max(bsf_baseline, 1e-9) if (bsf_peak + bsf_sidebands_peak) > 2 * bsf_baseline else 0)
    B_score = np.mean(bsf_scores)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}
