import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    env_spec, _ = tb.envelope_spectrum(x, fs, prewhiten=True)  # rule preprocessing

    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    f1, _ = tb.line_amplitude(env_spec[0], env_spec[1], BPFO, tol=0.02)  # rule R1 evidence
    f2, _ = tb.line_amplitude(env_spec[0], env_spec[1], 2*BPFO, tol=0.02)  # rule R1 evidence
    f3, _ = tb.line_amplitude(env_spec[0], env_spec[1], 3*BPFO, tol=0.02)  # rule R1 evidence
    sb1 = tb.sideband_snr(env_spec[0], env_spec[1], BPFO, fr, tol_hz=1.0, bg_hz=4.0)  # rule R1 modulation
    sb2 = tb.sideband_snr(env_spec[0], env_spec[1], 2*BPFO, fr, tol_hz=1.0, bg_hz=4.0)  # rule R1 modulation
    sb3 = tb.sideband_snr(env_spec[0], env_spec[1], 3*BPFO, fr, tol_hz=1.0, bg_hz=4.0)  # rule R1 modulation
    OR_score = np.mean([f1, f2, f3]) * np.mean([sb1, sb2, sb3]) if f1 > 0 and f2 > 0 and f3 > 0 and sb1 > 0 and sb2 > 0 and sb3 > 0 else 0  # rule R1 condition

    # rule R2
    BPFI = ff["BPFI"]
    f1, _ = tb.line_amplitude(env_spec[0], env_spec[1], BPFI, tol=0.02)  # rule R2 evidence
    f2, _ = tb.line_amplitude(env_spec[0], env_spec[1], 2*BPFI, tol=0.02)  # rule R2 evidence
    f3, _ = tb.line_amplitude(env_spec[0], env_spec[1], 3*BPFI, tol=0.02)  # rule R2 evidence
    sb1 = tb.sideband_snr(env_spec[0], env_spec[1], BPFI, fr, tol_hz=1.0, bg_hz=4.0)  # rule R2 modulation
    sb2 = tb.sideband_snr(env_spec[0], env_spec[1], 2*BPFI, fr, tol_hz=1.0, bg_hz=4.0)  # rule R2 modulation
    sb3 = tb.sideband_snr(env_spec[0], env_spec[1], 3*BPFI, fr, tol_hz=1.0, bg_hz=4.0)  # rule R2 modulation
    IR_score = np.mean([f1, f2, f3]) * np.mean([sb1, sb2, sb3]) if f1 > 0 and f2 > 0 and f3 > 0 and sb1 > 0 and sb2 > 0 and sb3 > 0 else 0  # rule R2 condition

    # rule R3
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    f1, _ = tb.line_amplitude(env_spec[0], env_spec[1], BSF, tol=0.02)  # rule R3 evidence
    f2, _ = tb.line_amplitude(env_spec[0], env_spec[1], 2*BSF, tol=0.02)  # rule R3 evidence
    f3, _ = tb.line_amplitude(env_spec[0], env_spec[1], 3*BSF, tol=0.02)  # rule R3 evidence
    sb1 = tb.sideband_snr(env_spec[0], env_spec[1], BSF, FTF, tol_hz=1.0, bg_hz=4.0)  # rule R3 modulation
    sb2 = tb.sideband_snr(env_spec[0], env_spec[1], 2*BSF, FTF, tol_hz=1.0, bg_hz=4.0)  # rule R3 modulation
    sb3 = tb.sideband_snr(env_spec[0], env_spec[1], 3*BSF, FTF, tol_hz=1.0, bg_hz=4.0)  # rule R3 modulation
    B_score = np.mean([f1, f2, f3]) * np.mean([sb1, sb2, sb3]) if f1 > 0 and f2 > 0 and f3 > 0 and sb1 > 0 and sb2 > 0 and sb3 > 0 else 0  # rule R3 condition

    return {"OR": OR_score, "IR": IR_score, "B": B_score}
