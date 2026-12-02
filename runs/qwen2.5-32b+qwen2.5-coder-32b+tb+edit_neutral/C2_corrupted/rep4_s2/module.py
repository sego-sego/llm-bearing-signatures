import numpy as np
import scipy.signal as signal
import scipy.fft as fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the raw data according to the shaft rotation frequency
    resampled_x = signal.resample(x, int(len(x) * ff["fr"] / fs))
    resampled_fs = ff["fr"]

    # Apply envelope analysis using high-frequency resonance
    env = tb.envelope(resampled_x, resampled_fs)

    # Use bispectral analysis to identify nonlinear phase couplings
    f, S = tb.envelope_spectrum(env, resampled_fs, prewhiten=True)

    # rule R1
    # fault: OR, base_frequency: BPFO, domain: envelope_spectrum, evidence: harmonics k*BPFO, k=1..3
    # modulation: sidebands spaced by fr, condition: amplitude of BPFO and its harmonics significantly higher
    or_score = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)

    # rule R2
    # fault: IR, base_frequency: BPFI, domain: envelope_spectrum, evidence: harmonics k*BPFI, k=1..3
    # modulation: sidebands spaced by fr, condition: amplitude of BPFI and its harmonics significantly higher
    ir_score = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0) + \
               tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)

    # rule R3
    # fault: B, base_frequency: BSF, domain: envelope_spectrum, evidence: harmonics k*BSF, k=1..3
    # modulation: sidebands spaced by fr, condition: amplitude of BSF and its harmonics significantly higher
    b_score = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0) + \
              tb.sideband_snr(f, S, ff["BSF"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)

    return {"OR": or_score, "IR": ir_score, "B": b_score}
