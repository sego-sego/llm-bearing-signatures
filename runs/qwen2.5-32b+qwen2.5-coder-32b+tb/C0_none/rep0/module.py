import numpy as np
import scipy.signal as signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    x_hp = tb.highpass(x, fs, 1.0)  # rule preprocessing apply high-pass filter
    f_env, S_env = tb.envelope_spectrum(x_hp, fs, prewhiten=True)  # rule preprocessing compute envelope spectrum
    crest = tb.crest_factor(x_hp)  # rule preprocessing compute time-domain statistics

    # Rule R1: Outer Race fault
    bpfo = ff["BPFO"]
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, bpfo, tol=0.02)  # rule R1 evidence and modulation
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, bpfo, ff["fr"], tol_hz=0.02*bpfo)  # rule R1 evidence and modulation
    OR_score = OR_harmonic_snr + OR_sideband_snr if crest > 1.5 else 0.0  # rule R1 condition and confidence

    # Rule R2: Inner Race fault
    bpfi = ff["BPFI"]
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, bpfi, tol=0.02)  # rule R2 evidence and modulation
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, bpfi, ff["fr"], tol_hz=0.02*bpfi)  # rule R2 evidence and modulation
    IR_score = IR_harmonic_snr + IR_sideband_snr if crest > 1.5 else 0.0  # rule R2 condition and confidence

    # Rule R3: Ball fault
    bsf = ff["BSF"]
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, bsf, tol=0.02)  # rule R3 evidence and modulation
    B_sideband_snr = tb.sideband_snr(f_env, S_env, bsf, ff["fr"], tol_hz=0.02*bsf)  # rule R3 evidence and modulation
    B_score = B_harmonic_snr + B_sideband_snr if crest > 1.5 else 0.0  # rule R3 condition and confidence

    # Rule R4: Inner Race fault (fundamental train frequency)
    ftf = ff["FTF"]
    f, S = tb.spectrum(x_hp, fs)
    FTF_harmonic_snr = tb.harmonic_snr(f, S, ftf, tol=0.02)  # rule R4 evidence
    IR_FTF_score = FTF_harmonic_snr if crest > 1.5 else 0.0  # rule R4 condition and confidence

    # Combine scores for IR
    IR_score = max(IR_score, IR_FTF_score)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
