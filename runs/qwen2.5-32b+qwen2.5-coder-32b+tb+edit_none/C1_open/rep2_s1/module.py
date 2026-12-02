import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Apply high-frequency resonance band-pass filtering
    x_filtered = tb.bandpass(x, fs, 100, 2000)  # Assuming a typical band for bearing faults
    
    # rule preprocessing: Perform envelope detection using high-frequency carrier signal
    env_spectrum, _ = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule preprocessing: Calculate bispectrum for non-linear phase coupling analysis
    # (Note: Bispectrum calculation is omitted here as it is not directly used in the scoring rules)
    
    # rule R1: Outer Race Fault (OR) evidence scoring
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    or_score = tb.sideband_snr(env_spectrum, _, BPFO, fr, n_harm=3, tol_hz=int(0.02 * fs / len(x)), bg_hz=int(8 * fs / len(x)))
    
    # rule R2: Inner Race Fault (IR) evidence scoring
    BPFI = ff["BPFI"]
    ir_score = tb.sideband_snr(env_spectrum, _, BPFI, fr, n_harm=3, tol_hz=int(0.02 * fs / len(x)), bg_hz=int(8 * fs / len(x)))
    
    # rule R3: Ball Fault (B) evidence scoring
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    ball_score = tb.sideband_snr(env_spectrum, _, 2*BSF, FTF, n_harm=3, tol_hz=int(0.02 * fs / len(x)), bg_hz=int(8 * fs / len(x)))
    
    return {"OR": or_score, "IR": ir_score, "B": ball_score}
