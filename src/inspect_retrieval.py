"""Show what Stage A will receive in each condition and whether the key topics are covered.

usage: python src/inspect_retrieval.py corpus/build [--retriever bm25|e5] [--max_chunks 12]

For every topic: how many chunks in the whole corpus mention it (what is possible) and which
retrieved chunks do (what the model actually gets). Run before the main experiment and
fix the corpus/retriever then; changing them later makes runs incomparable.
"""
import argparse, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrieve

TOPICS = {
    "kinematic formulas": r"pitch diameter|contact angle|ball pass frequenc|\bBPF[OI]\b|cage frequenc|fundamental train|ball spin",
    "envelope / demodulation": r"envelope|demodulat|hilbert",
    "inner race: shaft-rate sidebands": r"inner (?:race|ring)[^.]{0,250}(?:sideband|modulat)|(?:sideband|modulat)[^.]{0,250}inner (?:race|ring)",
    "ball: cage modulation": r"(?:ball|rolling element)[^.]{0,250}(?:cage|FTF|train)",
    "slip": r"\bslip",
    "deterministic removal / whitening": r"cepstr|whiten|discrete (?:frequency|component)|deterministic",
    "band selection / kurtosis": r"kurtos|kurtogram",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus_dir")
    ap.add_argument("--retriever", default="bm25")
    ap.add_argument("--max_chunks", type=int, default=12)
    ap.add_argument("--k_per_query", type=int, default=3)
    ap.add_argument("--max_per_doc", type=int, default=2)
    a = ap.parse_args()
    for cond in ("open", "corrupted", "irrelevant"):
        path = os.path.join(a.corpus_dir, cond + ".jsonl")
        if not os.path.exists(path):
            continue
        allc = retrieve.load_chunks(path)
        got = retrieve.retrieve(allc, a.retriever, a.k_per_query, a.max_chunks, a.max_per_doc)
        print(f"\n===== {cond}: {len(got)} chunks retrieved from {len(allc)} =====")
        for c in got:
            print(f"  {c['chunk_id']:22s} | {' '.join(c['text'].split())[:110]}")
        if cond == "corrupted":
            continue   # same chunks as open (different wording), coverage identical by construction
        print(f"  {'topic':38s} {'in corpus':>9s}   retrieved chunks")
        for name, rx in TOPICS.items():
            n_all = sum(bool(re.search(rx, c["text"], re.I)) for c in allc)
            hits = [c["chunk_id"] for c in got if re.search(rx, c["text"], re.I)]
            mark = "ok " if hits else ("-- " if n_all else "   ")
            print(f"  {mark}{name:35s} {n_all:9d}   {', '.join(hits) if hits else '(none)'}")
    print("\nok = covered by retrieved chunks; -- = present in corpus but not retrieved (fix retrieval);"
          " blank = absent from corpus.")


if __name__ == "__main__":
    main()
