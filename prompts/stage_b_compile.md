# Stage B: compile rules into executable code (rules JSON -> Python module)

Placeholder filled by the harness: {RULES_JSON}. Stage B never sees documents: the only
knowledge channel from Stage A to the code is the rules JSON, which makes the two stages
separately auditable. Scheme A: the characteristic frequencies are computed by the harness
and passed in `ff`; the code never computes kinematics.

## SYSTEM

You are a senior signal-processing engineer. You write correct, self-contained, numerically
robust Python. You answer with one Python code block and nothing else.

## USER

Implement the diagnostic rules below as a Python module with exactly this public interface:

```python
def score_segment(x, fs, ff):
    """
    x  : 1-D numpy float array, one accelerometer record (about 1 s)
    fs : sampling rate, Hz (float)
    ff : dict of float, characteristic frequencies of this bearing at this speed, in Hz:
         ff["fr"]   shaft rotation frequency
         ff["FTF"]  fundamental train (cage) frequency
         ff["BPFO"] ball pass frequency, outer race
         ff["BPFI"] ball pass frequency, inner race
         ff["BSF"]  ball spin frequency
    returns dict {"OR": float, "IR": float, "B": float}
        each value is a fault-evidence score; larger means stronger evidence for that fault.
        Scores need not be calibrated: the caller standardises each score against
        healthy-machine records and declares a fault when a standardised score exceeds 3.
    """
```

Requirements:
  - Allowed imports: numpy, scipy (scipy.signal, scipy.stats, scipy.fft), math. Nothing else.
  - No file, network, or OS access; no global mutable state; no printing.
  - Use the frequencies in `ff` as given; do not recompute them.
  - Frequency resolution is fs / len(x) Hz per FFT bin; convert between Hz and bin indices
    explicitly, and keep every array index inside the array.
  - Must not raise on any finite input of length >= 4096; always return finite floats
    (guard every division against zero).
  - Must run in under 0.5 s for a 12 000-sample record.
  - Follow the rules faithfully: preprocessing, base frequency, domain, evidence, modulation,
    tolerance. Where a rule is ambiguous, choose the standard engineering interpretation and
    state it in a one-line comment.
  - Put a comment "# rule <id>" next to the code implementing each rule.

Rules:
{RULES_JSON}

# Repair prompt (used only if validation fails; at most 2 rounds)

## USER

Your module failed validation with the error below. Return the full corrected module as one
Python code block, keeping the interface score_segment(x, fs, ff). Do not change the
diagnostic logic except as needed to fix the error.

Error:
{ERROR}
