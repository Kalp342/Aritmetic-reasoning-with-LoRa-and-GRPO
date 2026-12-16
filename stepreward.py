"""TRAINING-ONLY reward helper (option C, disclosed): checks the arithmetic of the intermediate
equalities the model writes, for partial credit in GRPO. Never used at inference."""
import re
_EXPR = re.compile(r"^[\d\s+\-*()]+$")
def _ev(s):
    s = s.strip()
    if not s or not _EXPR.match(s) or not re.search(r"\d", s):
        return None
    try:
        return eval(s, {"__builtins__": {}}, {})
    except Exception:
        return None

def step_stats(text):
    """Count arithmetic equalities in the model's own lines that hold / fail.
    Lines starting with '=' continue the previous line."""
    ok = bad = 0
    prev = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("FINAL"):
            continue
        parts = line.split("=")
        if parts[0].strip() == "" and prev is not None:
            parts[0] = str(prev)
        vals = [_ev(p) for p in parts]
        for a, b in zip(vals, vals[1:]):
            if a is None or b is None:
                continue
            if a == b: ok += 1
            else: bad += 1
        last = [v for v in vals if v is not None]
        prev = last[-1] if last else None
    return ok, bad
