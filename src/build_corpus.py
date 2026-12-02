"""Build chunked corpora for the experimental conditions.

usage:
  python src/build_corpus.py corpus/manifest.yaml corpus/build

Produces in the output dir:
  open.jsonl         C1: the open diagnostics corpus, chunked
  corrupted.jsonl    C2: same chunks with systematic, logged knowledge corruptions
  irrelevant.jsonl   C3: chunks of off-topic documents (manifest docs with role: irrelevant)
  build_log.json     sizes, hashes, leakage-filter hits, every corruption edit

Plain-text extraction: each manifest entry points to a .txt or a .pdf (extracted with
pdftotext if installed, otherwise with pypdf; see src/pdftext.py).
"""
import hashlib, json, os, re, subprocess, sys
import yaml

CHUNK_WORDS, OVERLAP_WORDS = 380, 60   # ~500 tokens, as in the original study

# Documents (or chunks) that mention the evaluation data would leak the answer.
LEAKAGE_PATTERNS = [r"case western", r"\bcwru\b", r"\b6205\b", r"\bIMS\b bearing", r"Paderborn", r"XJTU"]

# C2: swap race identity wherever it is tied to a bearing element or a fault frequency:
# BPFO<->BPFI always; outer<->inner when followed by race/ring/raceway or preceded by
# "frequency". A model that follows the documents then produces swapped kinematics,
# which check_rules.py detects exactly.
SWAP_TOKEN = re.compile(r"\b(BPFO|BPFI|outer|inner)\b", re.I)
SWAP_MAP = {"bpfo": "bpfi", "bpfi": "bpfo", "outer": "inner", "inner": "outer"}


def read_text(path):
    if path.lower().endswith(".pdf"):
        import pdftext
        return pdftext.text(path)
    return open(path, encoding="utf-8", errors="replace").read()


KEEP_LINE = re.compile(r"\b(?:BPF[OI]|BSF|FTF|cos|frequenc\w*|sideband\w*)\b|\s=\s", re.I)


def garbage_line(line):
    """OCR debris from figures in scanned reports: axis labels, plot text ('I I I i i _zr, /I').
    A line is garbage if fewer than half of its tokens are real words (>= 2 letters).
    Lines that look like formulas or mention fault frequencies are always kept."""
    toks = line.split()
    if not toks or KEEP_LINE.search(line):
        return False
    real = sum(bool(re.fullmatch(r"[(\[]?[A-Za-z][a-z'\-]+[.,;:)\]]?|[A-Z]{2,}[.,;:)]?", t)) for t in toks)
    return real / len(toks) < 0.5


def clean(t):
    t = re.sub(r"-\n(\w)", r"\1", t)             # de-hyphenate line breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(l for l in t.split("\n") if not garbage_line(l))
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def chunk(doc_id, text):
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    out = []
    for k, i in enumerate(range(0, max(1, len(words) - OVERLAP_WORDS), step)):
        out.append({"chunk_id": f"{doc_id}#{k:03d}", "doc_id": doc_id, "text": " ".join(words[i:i + CHUNK_WORDS])})
    return out


def leaks(text):
    return [p for p in LEAKAGE_PATTERNS if re.search(p, text, re.I)]


def junk_reason(text):
    """Chunks that carry no prose: figure axes and data tables, tables of contents,
    reference lists. Returns a reason string or None."""
    toks = text.split()
    if len(toks) < 60:
        return "too short"
    words = sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z'\-]+[.,;:)]?", t)) for t in toks) / len(toks)
    if words < 0.55:
        return f"mostly numbers/symbols (word share {words:.2f})"
    singles = sum(len(t) == 1 and t not in ("a", "A") for t in toks) / len(toks)
    if singles > 0.12:
        return f"OCR debris (single-character share {singles:.2f})"
    if len(re.findall(r"\.{5,}", text)) >= 3:
        return "table of contents"
    # reference lists: many years AND many author initials ("Smith J., Lee K.-H."), which
    # in-text citations ("Randall and Antoni 2011", "Sawalhi et al.") do not have
    n_years = len(re.findall(r"\b(?:19|20)\d\d\b", text))
    n_init = len(re.findall(r"\b[A-Z][A-Za-z'\-]+,? (?:[A-Z]\.[\s-]?){1,3}", text))   # surname + initials
    if n_years >= 8 and n_init / len(toks) > 0.04:
        return "reference list"
    return None


def _match_case(src, repl):
    if src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def corrupt(text):
    """Swap race identity in a single pass; return new text and the list of edits."""
    edits = []

    def repl(m):
        w = m.group(0)
        if w.lower() in ("outer", "inner"):
            after = m.string[m.end():m.end() + 25].lower()
            before = m.string[max(0, m.start() - 25):m.start()].lower()
            if not (re.match(r"[\s-]*(race|ring|raceway)", after) or "frequency" in before):
                return w
        new = _match_case(w, SWAP_MAP[w.lower()])
        edits.append({"from": w, "to": new})
        return new

    return SWAP_TOKEN.sub(repl, text), edits


def main(manifest_path, out_dir):
    man = yaml.safe_load(open(manifest_path))
    base = os.path.dirname(os.path.abspath(manifest_path))
    os.makedirs(out_dir, exist_ok=True)
    log = {"documents": [], "leakage_dropped": [], "junk_dropped": [], "corruption_edits": 0, "edits_sample": []}
    sets = {"open": [], "irrelevant": []}
    for d in man["documents"]:
        if d.get("enabled", True) is False:
            print(f"skip   {d['id']:16s} (enabled: false in manifest)")
            continue
        path = os.path.join(base, d["path"])
        raw = read_text(path)
        sha = hashlib.sha256(raw.encode()).hexdigest()[:16]
        role = d.get("role", "open")
        n_kept = 0
        for c in chunk(d["id"], clean(raw)):
            why = junk_reason(c["text"])
            if why:
                log["junk_dropped"].append({"chunk_id": c["chunk_id"], "reason": why,
                                            "head": " ".join(c["text"].split())[:80]})
                continue
            hit = leaks(c["text"])
            if hit and role == "open":
                log["leakage_dropped"].append({"chunk_id": c["chunk_id"], "patterns": hit})
                continue
            sets[role].append(c); n_kept += 1
        log["documents"].append({"id": d["id"], "role": role, "sha256_16": sha, "chunks": n_kept,
                                 "license": d.get("license"), "source": d.get("source")})
    corrupted = []
    for c in sets["open"]:
        t, e = corrupt(c["text"])
        corrupted.append({**c, "text": t, "n_edits": len(e)})
        log["corruption_edits"] += len(e)
        log["edits_sample"] += [{"chunk_id": c["chunk_id"], **x} for x in e[:3]]
    log["edits_sample"] = log["edits_sample"][:50]
    for name, rows in (("open", sets["open"]), ("corrupted", corrupted), ("irrelevant", sets["irrelevant"])):
        with open(os.path.join(out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log[name + "_chunks"] = len(rows)
    json.dump(log, open(os.path.join(out_dir, "build_log.json"), "w"), indent=1, ensure_ascii=False)
    for j in log["junk_dropped"]:
        print(f"junk   {j['chunk_id']:22s} {j['reason']:38s} | {j['head'][:60]}")
    summary = {k: v for k, v in log.items() if k not in ("edits_sample", "documents", "junk_dropped")}
    summary["junk_dropped"] = len(log["junk_dropped"])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
