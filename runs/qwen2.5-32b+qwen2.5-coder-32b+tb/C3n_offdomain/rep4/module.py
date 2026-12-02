import numpy as np
import scipy.fft as fft
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    env_spec, _ = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule preprocessing step 1
    cepstrum_quef, cepstrum_val = tb.cepstrum(x)  # rule preprocessing step 2

    # rule R1
    bpfo = ff["BPFO"]
    bpfo_harmonics_snr = tb.harmonic_snr(env_spec[0], env_spec[1], bpfo, n_harm=3, tol=0.02)  # rule R1 evidence
    bpfo_sidebands_snr = tb.sideband_snr(env_spec[0], env_spec[1], bpfo, ff["fr"], n_harm=3, tol_hz=0.02 * bpfo)  # rule R1 modulation
    or_score = bpfo_harmonics_snr + bpfo_sidebands_snr if bpfo_harmonics_snr > 0 and bpfo_sidebands_snr > 0 else 0  # rule R1 condition

    # rule R2
    bpfi = ff["BPFI"]
    bpfi_harmonics_snr = tb.harmonic_snr(env_spec[0], env_spec[1], bpfi, n_harm=3, tol=0.02)  # rule R2 evidence
    bpfi_sidebands_snr = tb.sideband_snr(env_spec[0], env_spec[1], bpfi, ff["fr"], n_harm=3, tol_hz=0.02 * bpfi)  # rule R2 modulation
    ir_score = bpfi_harmonics_snr + bpfi_sidebands_snr if bpfi_harmonics_snr > 0 and bpfi_sidebands_snr > 0 else 0  # rule R2 condition

    # rule R3
    bsf = ff["BSF"]
    bsf_line_snr = tb.line_snr(cepstrum_quef, cepstrum_val, bsf, tol=0.02)  # rule R3 evidence
    bsf_sidebands_snr = tb.sideband_snr(env_spec[0], env_spec[1], bsf, ff["fr"], n_harm=3, tol_hz=0.02 * bsf)  # rule R3 modulation
    b_score = bsf_line_snr[0] + bsf_sidebands_snr if bsf_line_snr[0] > 0 and bsf_sidebands_snr > 0 else 0  # rule R3 condition

    return {"OR": or_score, "IR": ir_score, "B": b_score}
