# What documents teach a language model about bearing diagnosis

Code, prompts, corpus and the complete experiment records for the paper

> Hramov, A.E.; Pisarchik, A.N. *What Documents Teach a Language Model About Bearing Diagnosis:
> Executable Fault Signatures Without Fault Labels.* Applied Sciences (submitted, 2026).

Archived version: DOI <!-- TODO: Zenodo DOI after the first release -->

## In short

A locally run language model reads retrieved passages from diagnostic documents and states
structured, cited rules for vibration-based bearing diagnosis (Stage A). A compiler model
turns the rules into a Python scoring function `score_segment(x, fs, ff)` (Stage B). The
harness fixes the bearing kinematics and the decision rule (z-scores against healthy records,
threshold 3), validates every program (static check, sandbox, contract and synthetic tests)
and evaluates it on the Case Western Reserve University (CWRU) bearing data **without any fault
label**, with the true and a placebo bearing geometry.

All models are open-weight models of 27–32 billion parameters, quantised to 4 bits and run
with Ollama on one laptop, without network access: the design targets closed industrial
environments in which documents and data may not leave the site. This repository uses only
public documents and public data.

Main finding: the outcome is decided by the demodulation band that the compiled program
actually uses (≥ 1500 Hz: 47 of 70 programs work; < 300 Hz: 6 of 61), for both model
families. Documents introduce the expert recipe (resonance band chosen by spectral kurtosis)
but omit its bandwidth condition; one expert sentence stating it restores the recipe.

## Repository layout

| Path | Content |
|---|---|
| `src/` | harness: corpus building, retrieval, prompting, validation, sandbox, evaluation, statistics |
| `src/run_all.py` | main experiment (conditions C0–C3, end-to-end, compiler and toolbox arms) |
| `src/context_controls.py` | context controls C0p (instruction only), C3s (scrambled), C3n (off-domain) |
| `src/expert_edit.py` | expert edits (bandwidth, neutral, continuous scores) and repeated compilations |
| `src/paper_stats.py` | all statistics of the paper (CIs, primary hypotheses, effective band, AUC, ICC) |
| `src/strategy_code.py` | pattern rule that codes the demodulation strategy (A/B/C/D) of a rule set |
| `src/dsp_toolbox.py` | neutral signal-processing toolbox offered to the compiler in the toolbox arm |
| `prompts/` | all prompts, verbatim |
| `reference/` | hand-written reference signature and hand-written strategies A, B, B ≥ 1500 Hz, D |
| `paper/` | scripts for the figures and for Section 2 (IMS) |
| `corpus/manifest.yaml` | documents, sources, licences and roles |
| `corpus/build/` | the chunked corpus used in the experiments (open, corrupted, irrelevant) |
| `corpus/controls/` | off-domain passages for the lexical-priming control |
| `config.paper.yaml` | configuration of the reported runs (models, seeds, repeats) |
| `models.md` | exact local models: Ollama version, quantisation, SHA-256 of the GGUF files |
| `mocks/`, `config.mock.yaml` | canned LLM replies for a quick test of the harness without any model |
| `runs/` | every run reported in the paper (see below) |
| `runs/_stats/` | statistics report and tables produced by `src/paper_stats.py` |
| `MANIFEST.sha256` | checksums of all files |

## Experiment records (`runs/`)

One folder per rule model and arm, one sub-folder per condition and repeat.

| Folder | Content |
|---|---|
| `qwen2.5-32b/`, `gemma3-27b/` | end-to-end arm: rules and code by the same model |
| `<rules model>+qwen2.5-coder-32b/` | fixed-compiler arm |
| `<rules model>+qwen2.5-coder-32b+tb/` | toolbox arm |
| `<...>+tb+edit_bandwidth/`, `+edit_neutral/`, `+edit_none/`, `+edit_bandwidth_continuous/` | expert edits; `repK_s1`, `repK_s2`: further compile seeds |
| `llama3.1-8b*/` | pilot with a smaller model (reported separately, not used in tests) |

Conditions: `C0_none`, `C1_open`, `C2_corrupted`, `C3_irrelevant`; controls `C0p_policy_only`,
`C3s_scrambled`, `C3n_offdomain`.

Each run folder contains `context.json` (passages given to the model), `stage_a_reply.txt`
and `rules.json` (the rules), `rules_check.json`, `kin_probe_reply.txt` (kinematics probe),
`stage_b_reply*.txt` and `module.py` (generated code), `validation.json` (contract and
synthetic tests), `cwru_scores.json` (scores of every CWRU segment with the true and the
placebo geometry) and `record.json` (all metrics). Expert-edit folders also contain
`rules_original.json`.

## Where each result of the paper comes from

| Paper | Produced by |
|---|---|
| Figure 1, Table 1 (IMS, Section 2) | `python paper/ims_section2.py test1_features.csv out/` (input: see below) |
| Tables of Section 5 (knowledge, performance, second model, context controls) | `python src/aggregate.py config.paper.yaml`, `python src/context_controls.py config.paper.yaml --summary` |
| Strategy coding | `python src/strategy_code.py runs/qwen2.5-32b` (and `runs/gemma3-27b`) |
| Hand-written strategies | `python src/eval_modules.py config.paper.yaml reference/strategies/*.py` |
| Primary hypotheses, effective band, thresholds, AUC, ICC, rule-level measures | `python src/paper_stats.py config.paper.yaml` → `runs/_stats/report.md` |
| Expert edit | `python src/expert_edit.py config.paper.yaml --summary` |
| Figures 3–5 | `python paper/make_figs.py runs/_stats/programs.csv paper/figures` |

The statistics and figures can be recomputed from the records in `runs/` without any
language model and without the CWRU data (except the bandwidth probe of `paper_stats.py`,
which runs the generated programs on a synthetic test record).

## Reproducing

```bash
pip install -r requirements.txt
```

1. **Quick test without any model** (checks the harness end to end with canned replies;
   needs the CWRU data, step 3):
   `python src/run_all.py config.mock.yaml`
2. **Models.** Install [Ollama](https://ollama.com) and create the models listed in
   `models.md` from the GGUF files (Q4_K_M) with `PARAMETER num_ctx 16384`. Generation is
   cached per run; re-running on the published records does not query the models again.
   Delete a run folder to regenerate it.
3. **CWRU data.** Download the 12 kHz drive-end files (normal baseline and 0.007–0.021 in
   faults) from the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
   into `data/CWRU/Data/` (layout `Normal/`, `12k_DE/`; see `src/cwru_data.py`).
4. **Corpus.** `corpus/build/` is the corpus used. To rebuild it from the sources:
   `python src/fetch_corpus.py corpus/manifest.yaml` and
   `python src/build_corpus.py corpus/manifest.yaml corpus/build`.
5. **Experiments.**
   ```bash
   python src/run_all.py config.paper.yaml --only qwen2.5-32b
   python src/run_all.py config.paper.yaml --only gemma3-27b
   python src/context_controls.py config.paper.yaml --conditions C0p_policy_only,C3s_scrambled,C3n_offdomain
   python src/expert_edit.py config.paper.yaml --edits bandwidth,neutral,none --seeds 0,1,2
   python src/expert_edit.py config.paper.yaml --rules-model gemma3-27b --sets "C1_open:1,3,4;C2_corrupted:0" --edits bandwidth,bandwidth_continuous,none --seeds 0,1,2
   ```
   A full run takes about two to three days on a 48 GB Apple-silicon laptop.
6. **Section 2 (IMS).** The script uses the per-file feature table of IMS Test 1 published by
   Hora and Rezapour (`data/test1_features.csv` in
   [bhavjeetsinghh/ims-bearing-label-free-early-warning](https://github.com/bhavjeetsinghh/ims-bearing-label-free-early-warning),
   MIT licence), computed by them from the raw NASA files, and the per-file health states
   distributed with [Miltos-90/Failure_Classification_of_Bearings](https://github.com/Miltos-90/Failure_Classification_of_Bearings).

## Licences

* Code: MIT (`LICENSE`).
* Experiment records, prompts and rules: CC BY 4.0.
* Corpus: each document keeps its own licence (`corpus/manifest.yaml`); all documents used
  are US Government works or CC BY. The corrupted corpus is a modification of the open
  corpus (fault names swapped) made for the experiment and must not be used as a source of
  diagnostic knowledge.
* `corpus/controls/offdomain_kant.json`: text of the `kantlipsum` LaTeX package
  (E. Gregorio), LPPL 1.3c.
* The CWRU and IMS data are not redistributed.

## Citation

See `CITATION.cff`. Please cite the paper; the archived version of this repository has its
own DOI on Zenodo.
