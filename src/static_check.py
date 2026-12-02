"""Static (AST) screening of generated code before it is ever executed."""
import ast

ALLOWED_IMPORTS = {"numpy", "scipy", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "breakpoint", "help", "memoryview"}


def check(code, extra_imports=()):
    """Return None if acceptable, else a human-readable reason (also fed to the repair prompt)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS | set(extra_imports):
                    return f"import of '{a.name}' is not allowed (allowed: numpy, scipy, math)"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS | set(extra_imports) or node.level:
                return f"import from '{node.module}' is not allowed (allowed: numpy, scipy, math)"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of '{node.id}' is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"dunder attribute access '{node.attr}' is not allowed"
        elif isinstance(node, ast.FunctionDef) and node.name == "score_segment":
            has_fn = len(node.args.args) == 3
    if not has_fn:
        return "module must define score_segment(x, fs, ff) with exactly 3 positional arguments"
    return None
