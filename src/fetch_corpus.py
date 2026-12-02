"""Download the documents listed in a corpus manifest and check them.

usage: python src/fetch_corpus.py corpus/manifest.yaml [--force]

For every entry with a `url`: download to `path` (relative to the manifest), check that it is a
real PDF (not an HTML error or bot-check page), record size, pages, sha256 and the title found
in the PDF metadata / first page, and write corpus/fetch_report.json. Already downloaded files
are kept unless --force. Failed entries are reported; download those by hand into `path`.
"""
import argparse, hashlib, json, os, sys, time
import requests
import yaml

UA = "Mozilla/5.0 (X11; Linux x86_64) research-corpus-fetch/1.0"


def pdf_info(path):
    import pdftext
    info = {"extractor": pdftext.backend()}
    try:
        info.update(pdftext.info(path))
        info["first_page_head"] = " ".join(pdftext.text(path, 1, 1).split())[:200]
        full = pdftext.text(path)
        info["n_words"] = len(full.split())
        low = full.lower()
        info["mentions"] = {k: low.count(k) for k in ("bpfo", "bpfi", "envelope", "case western", "cwru", "6205")}
        if info["n_words"] < 50:
            info["warning"] = "almost no extractable text: scanned PDF? run OCR (ocrmypdf) before building"
    except Exception as e:
        info["warning"] = f"text extraction failed: {e}"[:200]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(a.manifest))
    man = yaml.safe_load(open(a.manifest))
    report = []
    for d in man["documents"]:
        if d.get("enabled", True) is False:
            print(f"skip   {d['id']:16s} (enabled: false in manifest)")
            continue
        if not d.get("url"):
            continue
        dst = os.path.join(base, d["path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        row = {"id": d["id"], "role": d.get("role"), "url": d["url"], "path": d["path"]}
        try:
            if a.force or not os.path.exists(dst):
                r = requests.get(d["url"], headers={"User-Agent": UA}, timeout=120, allow_redirects=True)
                r.raise_for_status()
                if not r.content[:5] == b"%PDF-":
                    raise ValueError(f"not a PDF (content-type {r.headers.get('content-type')}): "
                                     "probably a landing or bot-check page; download by hand")
                open(dst, "wb").write(r.content)
                time.sleep(1.0)
            blob = open(dst, "rb").read()
            row.update(status="ok", bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), **pdf_info(dst))
        except Exception as e:
            row.update(status="failed", error=str(e)[:300])
        report.append(row)
        m = row.get("mentions", {})
        print(f"{row['status']:6s} {d['id']:16s} pages={row.get('pages', '-'):>4} words={row.get('n_words', '-'):>6} "
              f"cwru/6205={m.get('cwru', 0) + m.get('case western', 0)}/{m.get('6205', 0)} "
              f"{row.get('warning', row.get('error', ''))}")
    out = os.path.join(base, "fetch_report.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    n_ok = sum(r["status"] == "ok" for r in report)
    print(f"\n{n_ok}/{len(report)} documents ok; report: {out}")
    print("Check: titles in the report match the manifest; skf_cm5003 page count (preview rendition?).")
    sys.exit(0 if n_ok == len(report) else 1)


if __name__ == "__main__":
    main()
