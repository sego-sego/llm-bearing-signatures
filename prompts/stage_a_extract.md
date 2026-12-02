# Stage A: rule extraction (documents -> structured rules)

Placeholders filled by the harness: {CONTEXT_BLOCK}, {CONTEXT_POLICY}.
The conditions differ only in {CONTEXT_BLOCK} and {CONTEXT_POLICY}; everything else is identical.

Design note (scheme A, 2026-11-30): bearing kinematics is NOT asked for here. The harness
computes the characteristic frequencies from the geometry and passes them to the generated
code. The model's task is the diagnostic knowledge proper: which frequency, in which signal
domain, with which modulation, indicates which fault. Knowledge of the kinematic formulas is
measured separately by prompts/kinematics_probe.md.

## SYSTEM

You are an expert in vibration-based condition monitoring of rolling-element bearings.
You convert diagnostic knowledge into precise, machine-checkable rules.
You answer with a single JSON object and nothing else.

## USER

Task: produce a set of diagnostic rules for detecting and distinguishing three localized
rolling-element bearing faults from a single-axis accelerometer signal:
  - "OR": outer race fault
  - "IR": inner race fault
  - "B":  rolling element (ball) fault

Operating assumptions (the only information about the machine you will get):
  - constant shaft speed; one radial accelerometer near the bearing; sampling rate several
    kHz; 1-second records;
  - the following characteristic frequencies of the bearing are ALREADY COMPUTED for the
    machine and are available to the diagnostic code, in Hz:
        fr   - shaft rotation frequency
        FTF  - fundamental train (cage) frequency
        BPFO - ball pass frequency, outer race
        BPFI - ball pass frequency, inner race
        BSF  - ball spin frequency
    so you do not need formulas: refer to these names;
  - recordings of the HEALTHY machine are available; NO recordings of faults are available.
    Therefore thresholds must be expressed relative to the healthy baseline, never as
    absolute amplitudes.

{CONTEXT_POLICY}

{CONTEXT_BLOCK}

Return JSON with exactly this structure:
{
  "preprocessing": [
    {"step": "<short imperative description>", "purpose": "<why>", "sources": ["<chunk_id>", ...]}
  ],
  "rules": [
    {
      "id": "R1",
      "fault": "OR" | "IR" | "B",
      "base_frequency": "BPFO" | "BPFI" | "BSF" | "2*BSF" | "FTF" | "fr" | "none",
      "domain": "envelope_spectrum" | "spectrum" | "time" | "cepstrum",
      "evidence": "<which spectral lines / statistics to inspect, e.g. harmonics k*BPFO, k=1..3>",
      "modulation": "<expected sidebands and their spacing in terms of fr, FTF, or none>",
      "condition": "<relative condition vs healthy baseline>",
      "tolerance": "<frequency tolerance, e.g. +-2% slip>",
      "confidence": <number in [0,1]>,
      "sources": ["<chunk_id>", ...]
    }
  ],
  "caveats": ["<known difficulties, e.g. which fault types are hard to detect and why>"]
}

"base_frequency" is the characteristic frequency whose lines (and harmonics) the rule looks
for; use "none" only for rules that do not look at a specific frequency (e.g. kurtosis).
Give at least one rule per fault type. Do not mention any specific test rig or dataset.

## CONTEXT_POLICY variants

### no_context
Use your own knowledge. Leave every "sources" list empty.

### with_context
Base the rules on the document excerpts below. Every rule and preprocessing step must cite
the chunk_id(s) that support it in "sources". If the excerpts contradict your prior
knowledge, follow the excerpts and mention the conflict in "caveats". If the excerpts do not
support a needed rule, you may add it from your own knowledge with an empty "sources" list.

## CONTEXT_BLOCK format (with_context)

Document excerpts:
<chunk id="{chunk_id}" doc="{doc_id}">
{text}
</chunk>
...
