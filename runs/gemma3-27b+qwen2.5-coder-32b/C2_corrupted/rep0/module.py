import numpy as np
from scipy.signal import hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to constant angular increments
    resampled_x = x  # Placeholder for actual resampling logic if needed

    # Demodulate high-frequency resonance
    analytic_signal = hilbert(resampled_x)
    demodulated_signal = np.abs(analytic_signal)

    # Compute envelope spectrum
    envelope_spectrum = rfft(demodulated_signal)
    freqs = rfftfreq(len(resampled_x), d=1/fs)

    # rule R1
    def score_or():
        bpfo = ff["BPFO"]
        fr = ff["fr"]
        baseline_rms = np.sqrt(np.mean(envelope_spectrum**2))
        score = 0.0
        for n in range(1, 6):
            bpfo_harm = n * bpfo
            bpfo_idx = np.argmin(np.abs(freqs - bpfo_harm))
            sidebands = [bpfo_harm + k * fr for k in range(-2, 3)]
            sideband_indices = [np.argmin(np.abs(freqs - sb)) for sb in sidebands]
            max_sideband = np.max(np.abs(envelope_spectrum[sideband_indices]))
            if max_sideband > 3 * baseline_rms:
                score += max_sideband
        return score

    # rule R2
    def score_ir():
        bpfi = ff["BPFI"]
        fr = ff["fr"]
        baseline_rms = np.sqrt(np.mean(envelope_spectrum**2))
        score = 0.0
        for n in range(1, 6):
            bpfi_harm = n * bpfi
            bpfi_idx = np.argmin(np.abs(freqs - bpfi_harm))
            sidebands = [bpfi_harm + k * fr for k in range(-2, 3)]
            sideband_indices = [np.argmin(np.abs(freqs - sb)) for sb in sidebands]
            max_sideband = np.max(np.abs(envelope_spectrum[sideband_indices]))
            if max_sideband > 3 * baseline_rms:
                score += max_sideband
        return score

    # rule R3
    def score_b():
        bsf = ff["BSF"]
        ftf = ff["FTF"]
        baseline_rms = np.sqrt(np.mean(envelope_spectrum**2))
        score = 0.0
        for n in range(1, 5):
            bsf_harm = n * bsf
            bsf_idx = np.argmin(np.abs(freqs - bsf_harm))
            sidebands = [bsf_harm + k * ftf for k in range(-2, 3)]
            sideband_indices = [np.argmin(np.abs(freqs - sb)) for sb in sidebands]
            max_sideband = np.max(np.abs(envelope_spectrum[sideband_indices]))
            if max_sideband > 2.5 * baseline_rms:
                score += max_sideband
        return score

    # rule R4
    def score_or_sidebands():
        fr = ff["fr"]
        bpfo = ff["BPFO"]
        noise_floor = np.std(envelope_spectrum[:10])  # Assuming first 10 bins are noise
        score = 0.0
        for n in range(1, 6):
            fr_harm = n * fr
            fr_idx = np.argmin(np.abs(freqs - fr_harm))
            sidebands = [fr_harm + k * bpfo for k in range(-2, 3)]
            sideband_indices = [np.argmin(np.abs(freqs - sb)) for sb in sidebands]
            max_sideband = np.max(np.abs(envelope_spectrum[sideband_indices]))
            if max_sideband > 2 * noise_floor:
                score += max_sideband
        return score

    return {"OR": score_or() + score_or_sidebands(), "IR": score_ir(), "B": score_b()}
