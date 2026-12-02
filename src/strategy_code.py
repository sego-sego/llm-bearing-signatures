"""Pattern rule that codes the demodulation strategy of a rule set from its preprocessing steps
(Section "Coding of the demodulation strategy" of the paper).

  A  band-pass filtering around the characteristic fault frequencies (misconception)
  B  demodulation of a high-frequency resonance band, chosen by spectral kurtosis or resonance
  C  another or unspecified filter
  D  no filtering: envelope of the whole signal

Checked against the manual reading of the 20 rule sets of qwen2.5-32b (all agree).
usage: python src/strategy_code.py runs/qwen2.5-32b     (prints condition, rep, code, steps)
"""
import glob, json, os, re, sys

FILT = r"filter|band-?pass|high-?pass|low-?pass|demodulat"
FAULTF = r"characteristic frequenc|fault frequenc|defect frequenc|base frequenc|bpfo|bpfi|bsf|ftf"
RES = r"resonan|kurto"
RES_CTX = r"filter|band|demodulat|envelope|technique"


def steps_of(rules):
    pre = rules.get("preprocessing") or []
    if not isinstance(pre, list):
        pre = [pre]
    out = []
    for p in pre:
        if isinstance(p, dict):
            if "expert" in (p.get("sources") or []):
                continue          # expert edits are not part of the model's strategy
            out.append(str(p.get("step", "")))
        else:
            out.append(str(p))
    return out


def code(rules):
    st = [s.lower() for s in steps_of(rules)]
    if any(re.search(FILT, s) and re.search(FAULTF, s) for s in st):
        return "A"
    if any(re.search(RES, s) and re.search(RES_CTX, s) for s in st):
        return "B"
    if any(re.search(FILT, s) for s in st):
        return "C"
    return "D"


if __name__ == "__main__":
    for d in sorted(glob.glob(os.path.join(sys.argv[1], "*", "rep*", "rules.json"))):
        r = json.load(open(d))
        parts = d.split(os.sep)
        print(f"{parts[-3]:16s} {parts[-2]:6s} {code(r)}   " + " | ".join(steps_of(r))[:150])
