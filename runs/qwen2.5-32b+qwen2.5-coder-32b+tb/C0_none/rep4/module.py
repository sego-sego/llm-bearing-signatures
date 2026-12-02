import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing: Bandpass filter and envelope spectrum
    bpfo_band = (ff["BPFO"] * 0.98, ff["BPFO"] * 1.02)
    bpfi_band = (ff["BPFI"] * 0.98, ff["BPFI"] * 1.02)
    bsf_band = (ff["BSF"] * 0.98, ff["BSF"] * 1.02)
    bsf_harmonics_band = (ff["BSF"] * 1.98, ff["BSF"] * 2.02)
    
    x_bpfo = tb.bandpass(x, fs, *bpfo_band)
    x_bpfi = tb.bandpass(x, fs, *bpfi_band)
    x_bsf = tb.bandpass(x, fs, *bsf_band)
    x_bsf_harmonics = tb.bandpass(x, fs, *bsf_harmonics_band)
    
    _, es_bpfo = tb.envelope_spectrum(x_bpfo, fs)
    _, es_bpfi = tb.envelope_spectrum(x_bpfi, fs)
    f, s_bsf = tb.spectrum(x_bsf, fs)
    _, es_bsf_harmonics = tb.envelope_spectrum(x_bsf_harmonics, fs)
    
    # Rule R1: Outer Race fault evidence
    or_snr = tb.harmonic_snr(f, es_bpfo, ff["BPFO"], n_harm=3, tol=0.02)  # rule R1
    
    # Rule R2: Inner Race fault evidence
    ir_snr = tb.harmonic_snr(f, es_bpfi, ff["BPFI"], n_harm=3, tol=0.02)  # rule R2
    
    # Rule R3: Ball fault evidence
    bsf_snr = tb.harmonic_snr(f, es_bsf_harmonics, ff["BSF"], n_harm=3, tol=0.02)  # rule R3
    
    return {"OR": or_snr, "IR": ir_snr, "B": bsf_snr}
