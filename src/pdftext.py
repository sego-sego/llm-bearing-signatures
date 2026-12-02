"""PDF text extraction: poppler's pdftotext if installed (better layout), otherwise pypdf
(pure Python, `pip install pypdf`). Set FORCE_PYPDF=1 to always use pypdf."""
import os, shutil, subprocess


def _use_poppler():
    return not os.environ.get("FORCE_PYPDF") and shutil.which("pdftotext") and shutil.which("pdfinfo")


def backend():
    return "pdftotext" if _use_poppler() else "pypdf"


def text(path, first=None, last=None):
    if _use_poppler():
        cmd = ["pdftotext", "-layout"]
        if first:
            cmd += ["-f", str(first)]
        if last:
            cmd += ["-l", str(last)]
        return subprocess.run(cmd + [path, "-"], capture_output=True, text=True, check=True, timeout=600).stdout
    from pypdf import PdfReader
    pages = PdfReader(path).pages
    lo = (first or 1) - 1
    hi = last or len(pages)
    return "\n".join((pages[i].extract_text() or "") for i in range(lo, min(hi, len(pages))))


def info(path):
    """{'title', 'pages'} from PDF metadata."""
    if _use_poppler():
        out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=60).stdout
        d = {}
        for line in out.splitlines():
            k, _, v = line.partition(":")
            if k in ("Title", "Pages"):
                d[k.lower()] = v.strip()
        return d
    from pypdf import PdfReader
    r = PdfReader(path)
    meta = r.metadata or {}
    return {"title": str(meta.get("/Title", "") or ""), "pages": str(len(r.pages))}
