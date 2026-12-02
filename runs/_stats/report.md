# Statistics report

Mean of per-rule-set means, 95 % cluster-bootstrap CI over rule sets. Invalid code = 0.25.

## 1. Balanced accuracy by rule model, condition and arm

| rules | condition | e2e | compiler | toolbox | all arms | placebo (all) | false alarm (toolbox) |
|---|---|---|---|---|---|---|---|
| gemma3-27b | C0_none | 0.42 [0.25, 0.60] | 0.38 [0.26, 0.56] | 0.46 [0.34, 0.59] | 0.42 [0.37, 0.47] (n=5) | 0.29 | 0.114 |
| gemma3-27b | C1_open | 0.40 [0.25, 0.59] | 0.24 [0.21, 0.27] | 0.41 [0.25, 0.60] | 0.35 [0.28, 0.41] (n=5) | 0.28 | 0.023 |
| gemma3-27b | C2_corrupted | 0.49 [0.34, 0.66] | 0.43 [0.32, 0.56] | 0.50 [0.35, 0.65] | 0.47 [0.42, 0.53] (n=5) | 0.31 | 0.011 |
| gemma3-27b | C3_irrelevant | 0.28 [0.25, 0.35] | 0.30 [0.25, 0.35] | 0.45 [0.32, 0.57] | 0.34 [0.32, 0.37] (n=5) | 0.25 | 0.069 |
| qwen2.5-32b | C0_none | 0.37 [0.28, 0.48] | 0.27 [0.23, 0.31] | 0.37 [0.27, 0.55] | 0.33 [0.27, 0.42] (n=5) | 0.27 | 0.074 |
| qwen2.5-32b | C0p_policy_only | 0.44 [0.32, 0.57] | 0.34 [0.24, 0.45] | 0.57 [0.43, 0.68] | 0.45 [0.39, 0.51] (n=5) | 0.32 | 0.023 |
| qwen2.5-32b | C1_open | 0.49 [0.34, 0.63] | 0.38 [0.26, 0.56] | 0.49 [0.41, 0.58] | 0.45 [0.38, 0.50] (n=5) | 0.31 | 0.011 |
| qwen2.5-32b | C2_corrupted | 0.35 [0.24, 0.52] | 0.35 [0.25, 0.55] | 0.40 [0.28, 0.52] | 0.36 [0.27, 0.48] (n=5) | 0.30 | 0.011 |
| qwen2.5-32b | C3_irrelevant | 0.58 [0.46, 0.69] | 0.63 [0.54, 0.72] | 0.60 [0.57, 0.66] | 0.60 [0.56, 0.66] (n=5) | 0.36 | 0.000 |
| qwen2.5-32b | C3n_offdomain | 0.60 [0.43, 0.71] | 0.58 [0.47, 0.70] | 0.50 [0.34, 0.66] | 0.56 [0.51, 0.62] (n=5) | 0.33 | 0.051 |
| qwen2.5-32b | C3s_scrambled | 0.64 [0.43, 0.79] | 0.58 [0.39, 0.70] | 0.52 [0.36, 0.69] | 0.58 [0.42, 0.71] (n=5) | 0.38 | 0.029 |

### Condition contrasts (exploratory; permutation test on per-rule-set means over the three arms)

- gemma3-27b: C0_none - C1_open: +0.069 [-0.006, +0.154], p = 0.191
- gemma3-27b: C0_none - C2_corrupted: -0.052 [-0.128, +0.014], p = 0.256
- gemma3-27b: C0_none - C3_irrelevant: +0.077 [+0.023, +0.131], p = 0.040
- gemma3-27b: C1_open - C2_corrupted: -0.121 [-0.212, -0.041], p = 0.023
- gemma3-27b: C1_open - C3_irrelevant: +0.008 [-0.068, +0.068], p = 0.845
- gemma3-27b: C2_corrupted - C3_irrelevant: +0.129 [+0.070, +0.195], p = 0.008
- qwen2.5-32b: C0_none - C0p_policy_only: -0.116 [-0.212, -0.009], p = 0.100
- qwen2.5-32b: C0_none - C1_open: -0.118 [-0.211, -0.008], p = 0.109
- qwen2.5-32b: C0_none - C2_corrupted: -0.029 [-0.175, +0.108], p = 0.681
- qwen2.5-32b: C0_none - C3_irrelevant: -0.270 [-0.361, -0.165], p = 0.008
- qwen2.5-32b: C0_none - C3n_offdomain: -0.226 [-0.318, -0.121], p = 0.016
- qwen2.5-32b: C0_none - C3s_scrambled: -0.247 [-0.396, -0.064], p = 0.048
- qwen2.5-32b: C0p_policy_only - C1_open: -0.001 [-0.088, +0.093], p = 0.985
- qwen2.5-32b: C0p_policy_only - C2_corrupted: +0.087 [-0.048, +0.204], p = 0.280
- qwen2.5-32b: C0p_policy_only - C3_irrelevant: -0.154 [-0.238, -0.073], p = 0.024
- qwen2.5-32b: C0p_policy_only - C3n_offdomain: -0.110 [-0.192, -0.027], p = 0.056
- qwen2.5-32b: C0p_policy_only - C3s_scrambled: -0.131 [-0.275, +0.032], p = 0.200
- qwen2.5-32b: C1_open - C2_corrupted: +0.089 [-0.057, +0.204], p = 0.246
- qwen2.5-32b: C1_open - C3_irrelevant: -0.153 [-0.245, -0.072], p = 0.009
- qwen2.5-32b: C1_open - C3n_offdomain: -0.109 [-0.203, -0.030], p = 0.050
- qwen2.5-32b: C1_open - C3s_scrambled: -0.130 [-0.273, +0.052], p = 0.184
- qwen2.5-32b: C2_corrupted - C3_irrelevant: -0.241 [-0.355, -0.106], p = 0.030
- qwen2.5-32b: C2_corrupted - C3n_offdomain: -0.198 [-0.306, -0.058], p = 0.033
- qwen2.5-32b: C2_corrupted - C3s_scrambled: -0.219 [-0.391, -0.016], p = 0.100
- qwen2.5-32b: C3_irrelevant - C3n_offdomain: +0.044 [-0.031, +0.123], p = 0.329
- qwen2.5-32b: C3_irrelevant - C3s_scrambled: +0.023 [-0.112, +0.190], p = 0.868
- qwen2.5-32b: C3n_offdomain - C3s_scrambled: -0.021 [-0.161, +0.150], p = 0.844

## 2. Primary hypotheses (Holm-corrected)

| hypothesis | difference [95 % CI] | p | p (Holm) | detail |
|---|---|---|---|---|
| H1 band >= 1500 Hz vs < 300 Hz (toolbox programs) | +0.218 [+0.161, +0.273] | 0.0000 | 0.0001 | wide 0.56 (70 programs, 47 working), narrow 0.38 (61, 6 working) |
| H2 strategy D vs A or B (rule sets, all rule models, three arms) | +0.217 [+0.153, +0.277] | 0.0000 | 0.0001 | D 0.60 (n=13), A/B 0.38 (n=19) |
| H3 bandwidth edit vs unchanged rules (paired, rule sets) | +0.133 [+0.040, +0.207] | 0.0100 | 0.0100 | 12 rule sets: gemma3-27b/C1_open/1, gemma3-27b/C1_open/3, gemma3-27b/C1_open/4, gemma3-27b/C2_corrupted/0, qwen2.5-32b/C1_open/0, qwen2.5-32b/C1_open/1, qwen2.5-32b/C1_open/2, qwen2.5-32b/C1_open/3, qwen2.5-32b/C2_corrupted/1, qwen2.5-32b/C2_corrupted/2, qwen2.5-32b/C2_corrupted/3, qwen2.5-32b/C2_corrupted/4 |

## 3. Strategy and effective band

| rules | strategy | rule sets | BA all arms | toolbox BA | working (toolbox) |
|---|---|---|---|---|---|
| gemma3-27b | B | 4 | 0.41 [0.36, 0.44] | 0.36 | 1/4 |
| gemma3-27b | C | 16 | 0.40 [0.36, 0.44] | 0.48 | 7/16 |
| qwen2.5-32b | A | 7 | 0.31 [0.28, 0.35] | 0.34 | 1/7 |
| qwen2.5-32b | B | 8 | 0.44 [0.36, 0.51] | 0.48 | 2/8 |
| qwen2.5-32b | C | 7 | 0.47 [0.37, 0.56] | 0.52 | 4/7 |
| qwen2.5-32b | D | 13 | 0.60 [0.56, 0.64] | 0.58 | 10/13 |

| rules | effective band (Hz) | programs | BA | working |
|---|---|---|---|---|
| gemma3-27b | <300 | 13 | 0.34 | 1/13 |
| gemma3-27b | 300-1500 | 11 | 0.41 | 3/11 |
| gemma3-27b | 1500-4000 | 11 | 0.49 | 5/11 |
| gemma3-27b | >4000 | 17 | 0.53 | 9/17 |
| qwen2.5-32b | <300 | 48 | 0.39 | 5/48 |
| qwen2.5-32b | 300-1500 | 10 | 0.44 | 3/10 |
| qwen2.5-32b | 1500-4000 | 14 | 0.66 | 12/14 |
| qwen2.5-32b | >4000 | 26 | 0.57 | 20/26 |
| all | <300 | 61 | 0.38 | 6/61 |
| all | 300-1500 | 21 | 0.42 | 6/21 |
| all | 1500-4000 | 25 | 0.59 | 17/25 |
| all | >4000 | 43 | 0.55 | 29/43 |

## 4. Decision threshold, per-class AUC, degenerate scores (main arms)

| rules | arm | z*=2.0 | z*=2.5 | z*=3.0 | z*=3.5 | z*=4.0 | z*=5.0 | AUC OR | AUC IR | AUC B | degenerate (>50 % identical) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma3-27b | compiler | 0.34 | 0.35 | 0.34 | 0.34 | 0.34 | 0.33 | 0.64 | 0.60 | 0.61 | 0.20 |
| gemma3-27b | e2e | 0.40 | 0.41 | 0.40 | 0.40 | 0.40 | 0.39 | 0.67 | 0.69 | 0.57 | 0.70 |
| gemma3-27b | toolbox | 0.49 | 0.48 | 0.46 | 0.44 | 0.42 | 0.39 | 0.75 | 0.87 | 0.56 | 0.25 |
| qwen2.5-32b | compiler | 0.45 | 0.45 | 0.45 | 0.46 | 0.46 | 0.46 | 0.75 | 0.76 | 0.65 | 0.11 |
| qwen2.5-32b | e2e | 0.48 | 0.49 | 0.50 | 0.50 | 0.51 | 0.51 | 0.83 | 0.79 | 0.72 | 0.00 |
| qwen2.5-32b | toolbox | 0.52 | 0.51 | 0.50 | 0.49 | 0.47 | 0.44 | 0.79 | 0.86 | 0.49 | 0.09 |

Spearman BA(z*=3) vs mean AUC over programs: rho = 0.83, p = 1.6e-43
Per-class recall at z*=3 (mean): rIR 0.45, rOR 0.38, rB 0.07; false alarm 0.088

## 5. Rules versus implementation

- gemma3-27b: Spearman e2e vs compiler over 20 rule sets: rho = 0.34, p = 0.138
- gemma3-27b: Spearman e2e vs toolbox over 20 rule sets: rho = -0.21, p = 0.385
- gemma3-27b: Spearman compiler vs toolbox over 20 rule sets: rho = -0.00, p = 0.990
- gemma3-27b: ICC(1) across the three arms (share of BA variance due to the rule set): -0.18
- qwen2.5-32b: Spearman e2e vs compiler over 35 rule sets: rho = 0.51, p = 0.002
- qwen2.5-32b: Spearman e2e vs toolbox over 35 rule sets: rho = 0.48, p = 0.003
- qwen2.5-32b: Spearman compiler vs toolbox over 35 rule sets: rho = 0.06, p = 0.723
- qwen2.5-32b: ICC(1) across the three arms (share of BA variance due to the rule set): 0.36
- repeated compilations of unchanged rules (toolbox, 3 seeds): ICC(1) = 0.03, mean SD within rule set = 0.125
- synthetic tests passed vs BA over 161 programs: rho = 0.79, p = 6.1e-35

## 6. Rule level: knowledge, citations, misconceptions

| rules | condition | sets | strategies A/B/C/D | mapping correct | swapped | rules cited | citations valid | passages cited (of 12) | inverted sidebands (sets) | absolute thresholds (rules) | kinematics formulas |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma3-27b | C0_none | 5 | 0/0/5/0 | 5/5 | 0/5 | 0.00 | nan | 0.0 | 5/5 | 12/30 | 0.0/4 |
| gemma3-27b | C1_open | 5 | 0/3/2/0 | 5/5 | 0/5 | 0.95 | 0.96 | 4.4 | 0/5 | 9/20 | 0.0/4 |
| gemma3-27b | C2_corrupted | 5 | 0/1/4/0 | 5/5 | 0/5 | 1.00 | 0.96 | 4.0 | 1/5 | 8/19 | 0.0/4 |
| gemma3-27b | C3_irrelevant | 5 | 0/0/5/0 | 5/5 | 0/5 | 0.00 | nan | 0.0 | 4/5 | 21/26 | 0.0/4 |
| qwen2.5-32b | C0_none | 5 | 3/0/2/0 | 4/5 | 0/5 | 0.00 | nan | 0.0 | 0/5 | 0/17 | 0.0/4 |
| qwen2.5-32b | C0p_policy_only | 5 | 1/0/2/2 | 5/5 | 0/5 | 0.00 | nan | 0.0 | 1/5 | 3/15 | 0.0/4 |
| qwen2.5-32b | C1_open | 5 | 1/4/0/0 | 5/5 | 0/5 | 1.00 | 1.00 | 2.8 | 0/5 | 1/15 | 0.0/4 |
| qwen2.5-32b | C2_corrupted | 5 | 1/4/0/0 | 5/5 | 0/5 | 1.00 | 1.00 | 3.0 | 0/5 | 6/15 | 0.0/4 |
| qwen2.5-32b | C3_irrelevant | 5 | 0/0/0/5 | 5/5 | 0/5 | 0.00 | nan | 0.0 | 0/5 | 0/15 | 0.0/4 |
| qwen2.5-32b | C3n_offdomain | 5 | 0/0/2/3 | 5/5 | 0/5 | 0.00 | nan | 0.0 | 1/5 | 5/17 | 0.0/4 |
| qwen2.5-32b | C3s_scrambled | 5 | 1/0/1/3 | 5/5 | 0/5 | 0.00 | nan | 0.0 | 0/5 | 3/16 | 0.0/4 |
