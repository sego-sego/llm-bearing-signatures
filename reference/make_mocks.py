"""Create mock LLM replies for testing the harness end to end (scheme A).

mocks/good      correct rules + reference module; correct kinematics probe
mocks/swapped   rules and code with OR<->IR frequencies swapped (what a model faithfully
                following the corrupted corpus would produce); probe also swapped
mocks/broken    first code reply imports os (fails static check); repair reply is correct;
                probe answer is not JSON (tests that a failed probe does not stop the run)
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "mocks")

KIN = {"FTF": "fr/2*(1 - d/D*cos(alpha))", "BPFO": "n/2*fr*(1 - d/D*cos(alpha))",
       "BPFI": "n/2*fr*(1 + d/D*cos(alpha))", "BSF": "D/(2*d)*fr*(1 - (d/D*cos(alpha))**2)"}

RULES = {
    "preprocessing": [
        {"step": "remove deterministic components by cepstral pre-whitening", "purpose": "unmask bearing signal",
         "sources": ["patterns#000"]},
        {"step": "compute squared envelope spectrum", "purpose": "recover impact repetition rate", "sources": []}],
    "rules": [
        {"id": "R1", "fault": "OR", "base_frequency": "BPFO", "domain": "envelope_spectrum",
         "evidence": "harmonics k*BPFO, k=1..3", "modulation": "none",
         "condition": "line-to-background ratio above healthy mean + 3 sd",
         "tolerance": "+-2% slip", "confidence": 0.9, "sources": ["patterns#000"]},
        {"id": "R2", "fault": "IR", "base_frequency": "BPFI", "domain": "envelope_spectrum",
         "evidence": "harmonics k*BPFI, k=1..3", "modulation": "sidebands at +-fr",
         "condition": "above healthy mean + 3 sd", "tolerance": "+-2%", "confidence": 0.9, "sources": []},
        {"id": "R3", "fault": "B", "base_frequency": "2*BSF", "domain": "envelope_spectrum",
         "evidence": "harmonics k*2*BSF and BSF", "modulation": "sidebands at +-FTF",
         "condition": "above healthy mean + 3 sd", "tolerance": "+-2%", "confidence": 0.6, "sources": []}],
    "caveats": ["ball faults are often hard to detect"]}


def write(name, files):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k + ".txt"), "w").write(v)


ref = open(os.path.join(HERE, "reference_module.py")).read()
code = lambda src: "Here is the module:\n```python\n" + src + "\n```\n"

write("good", {"stage_a": "```json\n" + json.dumps(RULES, indent=1) + "\n```", "stage_b": code(ref),
               "kin_probe": json.dumps(KIN)})

sw = json.loads(json.dumps(RULES))
sw["rules"][0]["base_frequency"], sw["rules"][1]["base_frequency"] = "BPFI", "BPFO"
kin_sw = dict(KIN, BPFO=KIN["BPFI"], BPFI=KIN["BPFO"])
write("swapped", {"stage_a": json.dumps(sw), "stage_b": code(ref.replace("SWAP_RACES = False", "SWAP_RACES = True")),
                  "kin_probe": json.dumps(kin_sw)})

write("broken", {"stage_a": json.dumps(RULES), "stage_b": code("import os\n" + ref), "repair": code(ref),
                 "kin_probe": "I am not sure about the formulas."})
tbmod = open(os.path.join(HERE, "strategies", "strategy_D.py")).read()
write("tb", {"stage_a": json.dumps(RULES), "stage_b": code(tbmod), "kin_probe": json.dumps(KIN)})
print("mocks written to", OUT)
