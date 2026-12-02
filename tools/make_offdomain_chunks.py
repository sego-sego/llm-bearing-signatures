"""Build corpus/controls/offdomain_kant.json: 12 consecutive passages of 380 words (the size of
the C3 passages) of English pseudo-philosophical text from the kantlipsum LaTeX package
(Enrico Gregorio, LPPL 1.3c; text after Mark Pilgrim's "Kant generator"). The text has no
technical vocabulary; it is used for the lexical-priming control (C3n).

usage: python tools/make_offdomain_chunks.py $(kpsewhich kantlipsum.sty)
"""
import json, os, re, sys

N_CHUNKS, N_WORDS = 12, 380
s = open(sys.argv[1], encoding="utf-8").read()
paras = re.findall(r'\\__kgl_newpara:n\s*\{(.*?)\}\s*(?=\\__kgl_newpara|%|\\)', s, re.S)
txt = " ".join(p.replace("\n", " ") for p in paras)
txt = re.sub(r"\\[a-zA-Z_:]+\s*", "", txt)
txt = re.sub(r"[{}~]|#1", " ", txt)
w = txt.split()
assert len(w) >= N_CHUNKS * N_WORDS
chunks = [{"chunk_id": f"kant#{i:03d}", "doc_id": "kant",
           "text": " ".join(w[i * N_WORDS:(i + 1) * N_WORDS])} for i in range(N_CHUNKS)]
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus", "controls", "offdomain_kant.json")
json.dump(chunks, open(out, "w"), indent=1)
print("wrote", out)
