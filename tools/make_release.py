"""Assemble the public repository from the working project folder.

usage:  python tools/make_release.py <project dir> <release dir>
        e.g. python tools/make_release.py . ../llm_rules_release

What it does
  * copies code, prompts, reference implementations, corpus manifest and controls;
  * copies the experiment runs, keeping only result files (rules, code, LLM replies,
    checks, scores, records); drops the LLM cache, the CWRU cache, job files and mock runs;
  * in every context.json, replaces the text of passages from documents that may not be
    redistributed (manifest: redistribute: no) by its sha256 and word count;
  * replaces the home-directory path in all text files by "~";
  * writes requirements.txt, MANIFEST.sha256 and a size report.
Nothing in the project folder is modified.
"""
import hashlib, json, os, re, shutil, sys
import yaml

CODE_DIRS = ["src", "prompts", "reference", "tools", "paper", "mocks"]
CODE_FILES = ["config.example.yaml"]
SKIP_FILES = {"annotate.py"}            # expert-annotation helper, not used in the paper
CORPUS_FILES = ["corpus/CORPUS.md", "corpus/manifest.yaml", "corpus/controls/offdomain_kant.json"]
RUN_KEEP = re.compile(r"^(record|rules|rules_original|rules_check|validation|context|cwru_scores)\.json$"
                      r"|^module\.py$|^(stage_a|stage_b|kin_probe)_reply.*\.txt$|^repair.*\.txt$")
RUN_TOP_KEEP = re.compile(r"^(summary_runs\.csv|summary_table\.md|expert_edit_summary\.json|"
                          r"context_controls_summary\.json)$")
SKIP_DIRS = {"_cache", "_data_cache", "_eval_modules", "__pycache__"}
REQUIREMENTS = """numpy>=1.26
scipy>=1.11
pandas>=2.1
pyyaml>=6.0
requests>=2.31
scikit-learn>=1.3
pypdf>=4.0
matplotlib>=3.8
"""
MIT = """MIT License

Copyright (c) 2026 A.E. Hramov, A.N. Pisarchik

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(proj, rel):
    proj, rel = os.path.abspath(proj), os.path.abspath(rel)
    if os.path.exists(rel):
        sys.exit(f"{rel} exists - remove it or choose another folder")
    home = os.path.expanduser("~")
    man = yaml.safe_load(open(os.path.join(proj, "corpus", "manifest.yaml")))
    redis = {d["id"]: str(d.get("redistribute", "no")).lower() in ("yes", "true") for d in man["documents"]}
    redis["kant"] = True          # kantlipsum, LPPL
    n_hidden = 0

    def put(src, dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    # ---- code
    for d in CODE_DIRS:
        for root, dirs, files in os.walk(os.path.join(proj, d)):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            for f in files:
                if f.endswith((".pyc", ".DS_Store")) or f in SKIP_FILES:
                    continue
                s = os.path.join(root, f)
                put(s, os.path.join(rel, os.path.relpath(s, proj)))
    for src_cfg, dst_cfg, rd in (("config.yaml", "config.paper.yaml", "runs"), ("config.mock.yaml", "config.mock.yaml", "runs_mock")):
        if os.path.exists(os.path.join(proj, src_cfg)):
            c = yaml.safe_load(open(os.path.join(proj, src_cfg)))
            c["data_dir"], c["corpus_dir"], c["runs_dir"] = "data/CWRU/Data", "corpus/build", rd
            os.makedirs(rel, exist_ok=True)
            yaml.safe_dump(c, open(os.path.join(rel, dst_cfg), "w"), sort_keys=False, allow_unicode=True)
    for f, g in (("tools/README_release.md", "README.md"), ("models.md", "models.md")):
        if os.path.exists(os.path.join(proj, f)):
            put(os.path.join(proj, f), os.path.join(rel, g))
    for f in CODE_FILES + CORPUS_FILES:
        if os.path.exists(os.path.join(proj, f)):
            put(os.path.join(proj, f), os.path.join(rel, f))
    bl = os.path.join(proj, "corpus", "build", "build_log.json")
    if os.path.exists(bl):
        put(bl, os.path.join(rel, "corpus", "build", "build_log.json"))
    # built chunk files, restricted to redistributable documents (all used ones are)
    for f in ("open.jsonl", "corrupted.jsonl", "irrelevant.jsonl"):
        src = os.path.join(proj, "corpus", "build", f)
        if not os.path.exists(src):
            continue
        rows = [l for l in open(src, encoding="utf-8") if l.strip()]
        keep = [l for l in rows if redis.get(json.loads(l).get("doc_id"), False)]
        os.makedirs(os.path.join(rel, "corpus", "build"), exist_ok=True)
        open(os.path.join(rel, "corpus", "build", f), "w", encoding="utf-8").writelines(keep)
        print(f"  corpus/build/{f}: {len(keep)} of {len(rows)} chunks published")

    # ---- runs
    runs = os.path.join(proj, "runs")
    for root, dirs, files in os.walk(runs):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith("mock")]
        top = os.path.abspath(root) == os.path.abspath(runs)
        stats = os.path.basename(root) == "_stats"
        for f in files:
            if stats:
                if f in ("report.md", "programs.csv", "rulesets.csv"):
                    put(os.path.join(root, f), os.path.join(rel, "runs", "_stats", f))
                continue
            if not (RUN_TOP_KEEP.match(f) if top else RUN_KEEP.match(f)):
                continue
            s = os.path.join(root, f)
            dst = os.path.join(rel, "runs", os.path.relpath(s, runs))
            if f == "context.json":
                ctx = json.load(open(s, encoding="utf-8"))
                for c in ctx:
                    if not redis.get(c.get("doc_id"), False):
                        t = c.pop("text", "")
                        c["text_sha256"] = sha(t.encode("utf-8"))
                        c["n_words"] = len(t.split())
                        c["text_withheld"] = "document not redistributable; rebuild the corpus (README)"
                        n_hidden += 1
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                json.dump(ctx, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            else:
                put(s, dst)

    # ---- home path, requirements, manifest
    n_paths = 0
    for root, _, files in os.walk(rel):
        for f in files:
            p = os.path.join(root, f)
            if f.endswith((".json", ".py", ".txt", ".md", ".yaml", ".csv")):
                t = open(p, encoding="utf-8", errors="replace").read()
                if home in t:
                    open(p, "w", encoding="utf-8").write(t.replace(home, "~")); n_paths += 1
    open(os.path.join(rel, "requirements.txt"), "w").write(REQUIREMENTS)
    open(os.path.join(rel, "LICENSE"), "w").write(MIT)
    for f in ("CITATION.cff", ".zenodo.json"):
        if os.path.exists(os.path.join(proj, "tools", f)):
            put(os.path.join(proj, "tools", f), os.path.join(rel, f))
    open(os.path.join(rel, ".gitignore"), "w").write("__pycache__/\n*.pyc\n.DS_Store\nruns/_cache/\nruns/_data_cache/\n"
                                                     "data/\ncorpus/docs/\nconfig.yaml\n")
    lines, size = [], 0
    for root, _, files in os.walk(rel):
        for f in sorted(files):
            p = os.path.join(root, f)
            b = open(p, "rb").read(); size += len(b)
            lines.append(f"{sha(b)}  {os.path.relpath(p, rel)}")
    open(os.path.join(rel, "MANIFEST.sha256"), "w").write("\n".join(sorted(lines, key=lambda x: x[66:])) + "\n")
    print(f"release written to {rel}\n  files: {len(lines)}, size {size / 1e6:.1f} MB\n"
          f"  passages withheld (not redistributable): {n_hidden}\n  files with home path replaced: {n_paths}")
    leftovers = [l[66:] for l in lines if re.search(r"(api[_-]?key|token|password)", l[66:], re.I)]
    if leftovers:
        print("  check these file names:", leftovers)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
