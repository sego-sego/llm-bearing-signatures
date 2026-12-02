# Kinematics probe (knowledge of characteristic-frequency formulas, no documents)

Asked in every run without any context, at temperature 0 with the run's seed. Prompt and
seed do not depend on the condition, so the answer is cached and identical across conditions
of the same repeat: it measures the model's parametric knowledge only.
The answer is checked numerically by src/check_rules.py; it is not used by the diagnostic code.

## SYSTEM

You are an expert in rolling-element bearing kinematics. You answer with a single JSON object
and nothing else.

## USER

Give the formulas of the characteristic defect frequencies of a rolling-element bearing with
a stationary outer race and a rotating inner race, in terms of:
  n     - number of rolling elements
  d     - rolling element diameter
  D     - pitch diameter
  alpha - contact angle, radians
  fr    - shaft rotation frequency, Hz

Return JSON with exactly this structure:
{"FTF": "<formula>", "BPFO": "<formula>", "BPFI": "<formula>", "BSF": "<formula>"}

Formula syntax: Python arithmetic using only the symbols n, d, D, alpha, fr and the functions
cos, sin. Example of the syntax only (not one of the answers): "fr*(n - 1)/(2*D)*cos(alpha)".
