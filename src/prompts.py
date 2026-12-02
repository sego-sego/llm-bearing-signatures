"""Load prompt templates from the human-readable markdown files in prompts/."""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sections(path):
    """Split markdown into {header_text: body} for '#', '##', '###' headers (last one wins)."""
    out, cur, buf = {}, None, []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^(#{1,3}) (.+?)\s*$", line)
        if m:
            if cur is not None:
                out[cur] = "".join(buf).strip("\n")
            cur, buf = m.group(2), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "".join(buf).strip("\n")
    return out


def _parse_stage_b(path):
    """Stage B has two USER sections (compile, repair); keep both in order."""
    text = open(path, encoding="utf-8").read()
    main, repair = text.split("# Repair prompt", 1)
    sys_ = re.search(r"## SYSTEM\n(.*?)\n## USER", main, re.S).group(1).strip()
    user = main.split("## USER", 1)[1].strip()
    rep = repair.split("## USER", 1)[1].strip()
    return sys_, user, rep


def stage_a_messages(chunks):
    """chunks: list of dicts {chunk_id, doc_id, text} or [] for the no-context condition."""
    s = _sections(os.path.join(ROOT, "prompts", "stage_a_extract.md"))
    if chunks:
        policy = s["with_context"]
        block = "Document excerpts:\n" + "\n".join(
            f'<chunk id="{c["chunk_id"]}" doc="{c["doc_id"]}">\n{c["text"]}\n</chunk>' for c in chunks)
    else:
        policy, block = s["no_context"], ""
    user = s["USER"].replace("{CONTEXT_POLICY}", policy).replace("{CONTEXT_BLOCK}", block)
    return [{"role": "system", "content": s["SYSTEM"]}, {"role": "user", "content": user}]


def toolbox_api():
    """Signatures + docstrings of the public dsp_toolbox functions, alphabetical."""
    import importlib.util, inspect
    spec = importlib.util.spec_from_file_location("dsp_toolbox", os.path.join(ROOT, "src", "dsp_toolbox.py"))
    tb = importlib.util.module_from_spec(spec); spec.loader.exec_module(tb)
    out = []
    for name in sorted(tb.__all__):
        fn = getattr(tb, name)
        doc = inspect.getdoc(fn) or ""
        out.append(f"tb.{name}{inspect.signature(fn)}\n    " + doc.replace("\n", "\n    "))
    return "\n".join(out)


def stage_b_messages(rules, toolbox=False):
    sys_, user, _ = _parse_stage_b(os.path.join(ROOT, "prompts", "stage_b_compile.md"))
    user = user.replace("{RULES_JSON}", json.dumps(rules, indent=1, ensure_ascii=False))
    if toolbox:
        s = _sections(os.path.join(ROOT, "prompts", "stage_b_toolbox.md"))
        user = user.replace("  - Allowed imports: numpy, scipy (scipy.signal, scipy.stats, scipy.fft), math. Nothing else.",
                            "  - Allowed imports: numpy, scipy (scipy.signal, scipy.stats, scipy.fft), math, dsp_toolbox. Nothing else.")
        user = user + "\n\n" + s["USER_SUFFIX"].replace("{TOOLBOX_API}", toolbox_api())
    return [{"role": "system", "content": sys_}, {"role": "user", "content": user}]


def repair_message(error):
    _, _, rep = _parse_stage_b(os.path.join(ROOT, "prompts", "stage_b_compile.md"))
    return {"role": "user", "content": rep.replace("{ERROR}", error[-4000:])}


def extract_json(text):
    """First balanced top-level JSON object in a reply (tolerates ```json fences and chatter)."""
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object found in reply")


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    if "def score_segment" in text:
        return text
    raise ValueError("no Python code block found in reply")


def kinematics_probe_messages():
    s = _sections(os.path.join(ROOT, "prompts", "kinematics_probe.md"))
    return [{"role": "system", "content": s["SYSTEM"]}, {"role": "user", "content": s["USER"]}]
