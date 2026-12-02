"""Retrieval of context chunks for Stage A.

Fixed query set (identical for every model and condition), round-robin over queries, at most
`max_per_doc` chunks from any one document, capped at `max_chunks`. Two retrievers:
  bm25 : built in, no dependencies (default; fully deterministic)
  e5   : intfloat/multilingual-e5-large via sentence-transformers (as in the original study)
For C3 (irrelevant) the same retriever is applied to the irrelevant corpus, so the model
receives the same number of chunks, just off-topic ones.
"""
import json, math, re
from collections import Counter

QUERIES = [
    "ball pass frequency outer race inner race formula pitch diameter rolling element diameter contact angle",
    "fundamental train cage frequency ball spin frequency formula",
    "envelope analysis demodulation of structural resonance excited by bearing impacts",
    "inner race defect sidebands at shaft rotation frequency amplitude modulation load zone",
    "rolling element ball defect modulated at cage frequency sidebands",
    "outer race defect harmonics stationary in load zone",
    "selection of demodulation frequency band spectral kurtosis",
    "removal of deterministic discrete frequency components gear and shaft harmonics before envelope analysis",
    "slip causes bearing fault frequencies to deviate from calculated values",
]


def load_chunks(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def _tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [_tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / max(1, len(self.docs))
        df = Counter(w for d in self.docs for w in set(d))
        N = len(self.docs)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, q):
        qs = _tok(q)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for w in qs:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def _e5_scores(chunks, queries):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("intfloat/multilingual-e5-large")
    P = m.encode(["passage: " + c["text"] for c in chunks], normalize_embeddings=True, batch_size=16)
    Q = m.encode(["query: " + q for q in queries], normalize_embeddings=True)
    return (Q @ P.T).tolist()


def retrieve(chunks, method="bm25", k_per_query=3, max_chunks=12, max_per_doc=2):
    if not chunks:
        return []
    S = _e5_scores(chunks, QUERIES) if method == "e5" else [BM25([c["text"] for c in chunks]).scores(q) for q in QUERIES]
    ranked = [sorted(range(len(chunks)), key=lambda i: -s[i]) for s in S]
    picked, per_doc, taken = [], Counter(), [0] * len(QUERIES)
    pos = [0] * len(QUERIES)
    # round-robin: each query in turn contributes its best chunk not yet picked and whose
    # document is below the cap, until every query has k_per_query or max_chunks is reached
    while len(picked) < max_chunks and any(t < k_per_query and p < len(chunks) for t, p in zip(taken, pos)):
        for qi, lst in enumerate(ranked):
            if len(picked) >= max_chunks or taken[qi] >= k_per_query:
                continue
            while pos[qi] < len(lst):
                i = lst[pos[qi]]
                pos[qi] += 1
                if i not in picked and per_doc[chunks[i]["doc_id"]] < max_per_doc:
                    picked.append(i)
                    per_doc[chunks[i]["doc_id"]] += 1
                    taken[qi] += 1
                    break
    # The per-document cap is soft: a corpus with few documents (the irrelevant corpus has 2)
    # must still deliver max_chunks, so that every condition gets the same amount of context.
    # Fill the remaining slots round-robin over queries, without the cap.
    pos = [0] * len(QUERIES)
    while len(picked) < min(max_chunks, len(chunks)):
        progressed = False
        for qi, lst in enumerate(ranked):
            while pos[qi] < len(lst) and lst[pos[qi]] in picked:
                pos[qi] += 1
            if pos[qi] < len(lst) and len(picked) < max_chunks:
                picked.append(lst[pos[qi]])
                progressed = True
        if not progressed:
            break
    return [chunks[i] for i in picked]
