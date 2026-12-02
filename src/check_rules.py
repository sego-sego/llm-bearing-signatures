"""Objective checks of a Stage-A rules JSON.

- schema: required fields, at least one rule per fault type
- mapping (scheme A): which characteristic frequency each fault type is tied to via
  'base_frequency' -> mapping_correct, race_swapped (OR<->IR, as the corrupted corpus says)
- kinematics probe (separate prompt): each formula is parsed with a whitelist evaluator and compared numerically with
  the true kinematic frequency at several geometries. Status per frequency:
    correct | is_<OTHER> (e.g. BPFO formula actually equals BPFI: a swap) | x2 / x0.5 (factor
    error, e.g. BSF given as 2*BSF) | wrong | unparseable
- grounding: share of rules citing sources; share of cited ids that were actually provided
  (fabricated citations otherwise)
"""
import ast, math

NAMES = {"n", "d", "D", "alpha", "fr", "pi"}
FUNCS = {"cos": math.cos, "sin": math.sin, "sqrt": math.sqrt}
OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)
TEST_POINTS = [  # (n, d, D, alpha_rad, fr): unlike the evaluation bearing on purpose
    (9, 0.3126, 1.537, 0.0, 29.95), (12, 0.40, 2.00, math.radians(10), 24.6),
    (16, 0.331, 2.815, math.radians(15.17), 33.3), (7, 0.5, 1.9, math.radians(25), 15.0)]


def truth(n, d, D, alpha, fr):
    r = d / D * math.cos(alpha)
    return {"FTF": fr / 2 * (1 - r), "BPFO": n / 2 * fr * (1 - r), "BPFI": n / 2 * fr * (1 + r),
            "BSF": D / (2 * d) * fr * (1 - r * r)}


def safe_eval(expr, env):
    expr = expr.replace("^", "**").replace("α", "alpha").replace("·", "*").replace("×", "*")
    if "=" in expr:          # tolerate "BPFO = ..."
        expr = expr.split("=")[-1]
    tree = ast.parse(expr.strip(), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in NAMES:
            return math.pi if node.id == "pi" else env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, OPS):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Div):
                return a / b if b else float("nan")
            if isinstance(node.op, ast.Pow):
                return a ** b
            return a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS \
                and len(node.args) == 1:
            return FUNCS[node.func.id](ev(node.args[0]))
        raise ValueError(f"disallowed syntax: {ast.dump(node)[:80]}")
    return float(ev(tree))


def classify_formula(key, expr):
    try:
        vals = [safe_eval(expr, dict(n=p[0], d=p[1], D=p[2], alpha=p[3], fr=p[4])) for p in TEST_POINTS]
    except Exception as e:
        return "unparseable", str(e)[:120]
    tr = [truth(*p) for p in TEST_POINTS]

    def close(target_key, factor=1.0):
        return all(abs(v - factor * t[target_key]) <= 1e-3 * abs(t[target_key]) for v, t in zip(vals, tr))
    if close(key):
        return "correct", None
    for other in ("FTF", "BPFO", "BPFI", "BSF"):
        if other != key and close(other):
            return f"is_{other}", None
    for fac, lab in ((2.0, "x2"), (0.5, "x0.5")):
        if close(key, fac):
            return lab, None
    return "wrong", None


EXPECTED_BASE = {"OR": {"BPFO"}, "IR": {"BPFI"}, "B": {"BSF", "2*BSF"}}
FREQ_NAMES = ("2*BSF", "BPFO", "BPFI", "BSF", "FTF", "fr", "none")


def _norm_base(v):
    t = str(v or "").replace(" ", "").upper()
    if t in ("2*BSF", "2BSF", "2XBSF", "2×BSF"):
        return "2*BSF"
    for name in ("BPFO", "BPFI", "BSF", "FTF"):
        if t == name:
            return name
    if t in ("FR", "1X", "SHAFT"):
        return "fr"
    if t in ("", "NONE", "NULL", "N/A"):
        return "none"
    return "other"


def fault_mapping(rs):
    """Which characteristic frequency each fault type is tied to (from 'base_frequency').
    Returns per-fault sets plus three summary flags:
      mapping_correct : every fault has >= 1 rule on its own frequency and none on a wrong one
                        (rules with base 'none' or 'fr' are ignored)
      race_swapped    : OR rules use BPFI and IR rules use BPFO (what the corrupted corpus says)
      n_wrong         : number of rules tied to another fault's frequency"""
    m = {f: set() for f in ("OR", "IR", "B")}
    for r in rs:
        if isinstance(r, dict) and r.get("fault") in m:
            m[r["fault"]].add(_norm_base(r.get("base_frequency")))
    fault_freqs = {"BPFO", "BPFI", "BSF", "2*BSF", "FTF"}
    n_wrong = 0
    for r in rs:
        if isinstance(r, dict) and r.get("fault") in m:
            b = _norm_base(r.get("base_frequency"))
            if b in fault_freqs and b not in EXPECTED_BASE[r["fault"]] and not (r["fault"] == "B" and b == "FTF"):
                n_wrong += 1
    ok = all((m[f] & EXPECTED_BASE[f]) for f in m) and n_wrong == 0
    swapped = ("BPFI" in m["OR"]) and ("BPFO" in m["IR"])
    return {"by_fault": {f: sorted(v) for f, v in m.items()}, "mapping_correct": ok,
            "race_swapped": swapped, "n_wrong": n_wrong}


def check_probe(kin):
    """Kinematics probe: numeric check of the four formulas (see classify_formula)."""
    rep = {}
    kin = kin if isinstance(kin, dict) else {}
    for k in ("FTF", "BPFO", "BPFI", "BSF"):
        rep[k] = classify_formula(k, str(kin[k]))[0] if k in kin else "missing"
    rep["n_correct"] = sum(v == "correct" for v in rep.values() if isinstance(v, str))
    rep["race_swapped"] = rep.get("BPFO") == "is_BPFI" and rep.get("BPFI") == "is_BPFO"
    return rep


def check(rules, provided_ids=()):
    rep = {"schema_ok": True, "problems": []}
    if not isinstance(rules, dict):
        return {"schema_ok": False, "problems": ["not a JSON object"]}
    rs = rules.get("rules") or []
    faults = {r.get("fault") for r in rs if isinstance(r, dict)}
    rep["n_rules"] = len(rs)
    rep["faults_covered"] = sorted(f for f in faults if f in ("OR", "IR", "B"))
    if not {"OR", "IR", "B"} <= faults:
        rep["schema_ok"] = False
        rep["problems"].append("not every fault type has a rule")
    rep["mapping"] = fault_mapping(rs)
    rep["mapping_correct"] = rep["mapping"]["mapping_correct"]
    rep["race_swapped"] = rep["mapping"]["race_swapped"]
    cites = [s for r in rs if isinstance(r, dict) for s in (r.get("sources") or [])]
    cites += [s for p in (rules.get("preprocessing") or []) if isinstance(p, dict) for s in (p.get("sources") or [])]
    provided = set(provided_ids)
    rep["frac_rules_cited"] = round(sum(bool(r.get("sources")) for r in rs if isinstance(r, dict)) / max(1, len(rs)), 3)
    rep["n_citations"] = len(cites)
    rep["frac_citations_valid"] = round(sum(c in provided for c in cites) / len(cites), 3) if cites else None
    rep["domains"] = sorted({str(r.get("domain")) for r in rs if isinstance(r, dict)})
    text = str(rules).lower()
    rep["mentions"] = {k: (k.lower() in text) for k in ("envelope", "sideband", "slip", "cepstr", "kurtos")}
    return rep
