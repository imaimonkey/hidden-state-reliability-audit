from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np

try:
    import sympy
    from sympy import simplify, sympify
except Exception:  # pragma: no cover - optional dependency fallback
    sympy = None
    simplify = None
    sympify = None


NUMBER_RE = re.compile(r"-?\d+\.\d+|-?\d+")
TEXT_WRAPPER_RE = re.compile(r"\\(?:text|operatorname|mathrm)\s*\{([^{}]*)\}")
TURN_MARKERS = (
    "\nUser: Question:",
    "\n\nUser: Question:",
    "\nUser:",
    "\n\nUser:",
    "User: Question:",
    "<|start_header_id|>user<|end_header_id|>",
    "<|eot_id|><|start_header_id|>user<|end_header_id|>",
)
SYMBOLIC_MARKERS = (
    "\\frac",
    "\\dfrac",
    "\\tfrac",
    "\\sqrt",
    "\\pi",
    "\\left",
    "\\right",
    "\\boxed",
    "\\pm",
    "\\sin",
    "\\cos",
    "\\tan",
    "\\cot",
    "\\sec",
    "\\csc",
    "\\log",
    "\\ln",
    "\\infty",
    "^",
)
ANCHOR_MARKERS = (
    "Therefore, the answer is",
    "The final answer is",
    "Final Answer:",
    "Answer:",
)


def _truncate_followup_turns(text: str) -> str:
    out = str(text)
    cut = len(out)
    for marker in TURN_MARKERS:
        idx = out.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return out[:cut]


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _strip_text_wrappers(text: str) -> str:
    out = str(text)
    prev = None
    while prev != out:
        prev = out
        out = TEXT_WRAPPER_RE.sub(r"\1", out)
    return out


def _contains_symbolic_marker(text: str) -> bool:
    source = str(text or "")
    if any(marker in source for marker in SYMBOLIC_MARKERS):
        return True
    plain = _normalize_space(_strip_text_wrappers(_strip_math_wrappers(source))).casefold()
    return bool(re.search(r"\b(?:sqrt|pi|sin|cos|tan|cot|sec|csc|log|ln|oo)\b", plain))


def _looks_exact_text_answer(text: str | None) -> bool:
    source = _canonicalize_exact_text(text)
    if source == "NULL":
        return False
    raw = _normalize_space(_strip_text_wrappers(_strip_math_wrappers(str(text or ""))))
    if _contains_symbolic_marker(raw):
        return False
    if re.search(r"\d", source):
        return False
    if re.search(r"[=^*/]", source):
        return False
    if re.search(r"\b[a-zA-Z]\s*[-+]\s*[a-zA-Z0-9]", source):
        return False
    return bool(re.search(r"[a-zA-Z]", source))


def _looks_math500_symbolic_answer(text: str | None) -> bool:
    source = _canonicalize_symbolic(text)
    raw = _normalize_space(_strip_text_wrappers(_strip_math_wrappers(str(text or ""))))
    if source == "NULL":
        return False
    if _contains_symbolic_marker(text):
        return True
    if re.search(r"\d", source):
        return True
    if re.search(r"[=^*/]", source):
        return True
    if re.search(r"\b[a-zA-Z]\s*[-+]\s*[a-zA-Z0-9]", source):
        return True
    return bool(re.search(r"\([^)]+,[^)]+\)", raw))


def _looks_plain_numeric_answer(text: str | None) -> bool:
    source = _strip_text_wrappers(_strip_math_wrappers(str(text or ""))).replace(",", "").strip()
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", source))


def infer_answer_verifier(dataset_name: str | None = None, answer_text: str | None = None) -> str:
    dataset_key = str(dataset_name or "").strip().lower()
    if "math500" in dataset_key or "math-500" in dataset_key:
        if _looks_exact_text_answer(answer_text):
            return "exact_text"
        if _looks_plain_numeric_answer(answer_text):
            return "numeric"
        if _looks_math500_symbolic_answer(answer_text):
            return "symbolic_math"
        return "numeric"
    text = str(answer_text or "")
    if _contains_symbolic_marker(text):
        return "symbolic_math"
    return "numeric"


def _skip_ws(text: str, idx: int) -> int:
    pos = int(idx)
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _extract_braced_content(text: str, start: int) -> tuple[str | None, int]:
    if start < 0 or start >= len(text) or text[start] != "{":
        return None, start
    depth = 0
    out = []
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
            if depth == 1:
                continue
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out), idx + 1
        if depth >= 1:
            out.append(ch)
    return None, start


def _extract_last_boxed(text: str) -> str | None:
    source = str(text)
    for token in ("\\boxed", "\\fbox"):
        start = source.rfind(token)
        if start == -1:
            continue
        pos = _skip_ws(source, start + len(token))
        if pos < len(source) and source[pos] == "{":
            body, end = _extract_braced_content(source, pos)
            if body is not None and end > pos:
                return body
    return None


def _strip_math_wrappers(text: str) -> str:
    out = str(text).strip()
    out = out.replace("\\left", "").replace("\\right", "")
    out = out.replace("\\!", "").replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    out = out.replace("\\$", "$")
    out = out.strip()
    if out.startswith("$") and out.endswith("$") and len(out) >= 2:
        out = out[1:-1].strip()
    out = out.replace("\\(", "(").replace("\\)", ")").replace("\\[", "[").replace("\\]", "]")
    return _normalize_space(out)


def _extract_anchor_tail(text: str) -> str:
    source = _truncate_followup_turns(str(text))
    for marker in ANCHOR_MARKERS:
        idx = source.rfind(marker)
        if idx != -1:
            tail = source[idx + len(marker) :]
            tail = tail.splitlines()[0] if tail.splitlines() else tail
            return tail.strip(" :.-\n\t")
    return source


def _latex_to_sympy_expr(text: str) -> str:
    out = _strip_math_wrappers(text)
    out = _strip_text_wrappers(out)
    out = out.replace("\\cdot", "*").replace("\\times", "*")
    out = out.replace("\\pi", "pi").replace("\\infty", "oo")
    out = out.replace("^", "**")

    for frac_cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while True:
            idx = out.find(frac_cmd)
            if idx == -1:
                break
            pos = _skip_ws(out, idx + len(frac_cmd))
            if pos >= len(out) or out[pos] != "{":
                out = out.replace(frac_cmd, "", 1)
                continue
            numerator, end_num = _extract_braced_content(out, pos)
            pos_den = _skip_ws(out, end_num)
            if numerator is None or pos_den >= len(out) or out[pos_den] != "{":
                out = out.replace(frac_cmd, "", 1)
                continue
            denominator, end_den = _extract_braced_content(out, pos_den)
            if denominator is None:
                out = out.replace(frac_cmd, "", 1)
                continue
            repl = f"(({_latex_to_sympy_expr(numerator)})/({_latex_to_sympy_expr(denominator)}))"
            out = out[:idx] + repl + out[end_den:]

    while True:
        idx = out.find("\\sqrt")
        if idx == -1:
            break
        pos = _skip_ws(out, idx + len("\\sqrt"))
        radical_power = None
        if pos < len(out) and out[pos] == "[":
            depth = 0
            start = pos + 1
            end = None
            for cursor in range(pos, len(out)):
                if out[cursor] == "[":
                    depth += 1
                elif out[cursor] == "]":
                    depth -= 1
                    if depth == 0:
                        end = cursor
                        break
            if end is not None:
                radical_power = out[start:end]
                pos = _skip_ws(out, end + 1)
        if pos >= len(out) or out[pos] != "{":
            out = out.replace("\\sqrt", "sqrt", 1)
            continue
        body, end = _extract_braced_content(out, pos)
        if body is None:
            out = out.replace("\\sqrt", "sqrt", 1)
            continue
        inner = _latex_to_sympy_expr(body)
        if radical_power is not None:
            repl = f"(({inner})**(1/({_latex_to_sympy_expr(radical_power)})))"
        else:
            repl = f"sqrt({inner})"
        out = out[:idx] + repl + out[end:]

    out = out.replace("{", "(").replace("}", ")")
    out = re.sub(r"\s+", " ", out)
    return out.strip(" .,:;")


def _top_level_parts(text: str) -> list[str]:
    source = _normalize_space(text)
    parts = []
    current = []
    depth = 0
    for ch in source:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_outer_parens(text: str) -> str:
    source = str(text).strip()
    pairs = {")": "(", "]": "[", "}": "{"}
    changed = True
    while changed and len(source) >= 2 and source[-1] in pairs and source[0] == pairs[source[-1]]:
        changed = False
        depth = 0
        for idx, ch in enumerate(source):
            if ch == source[0]:
                depth += 1
            elif ch == source[-1]:
                depth -= 1
            if depth == 0 and idx != len(source) - 1:
                return source
        source = source[1:-1].strip()
        changed = True
    return source


def _canonicalize_symbolic(text: str) -> str:
    boxed = _extract_last_boxed(text)
    source = boxed if boxed is not None else str(text)
    source = _extract_anchor_tail(source)
    source = _strip_math_wrappers(source)
    source = _latex_to_sympy_expr(source)
    if "=" in source and source.count("=") == 1:
        left, right = [part.strip() for part in source.split("=", 1)]
        if left and right and not left.startswith(("x", "y", "z")):
            source = right
    return _strip_outer_parens(source.strip(" .,:;")) or "NULL"


def _canonicalize_exact_text(text: str | None) -> str:
    if text is None:
        return "NULL"
    boxed = _extract_last_boxed(text)
    source = boxed if boxed is not None else str(text)
    source = _extract_anchor_tail(source)
    source = _strip_math_wrappers(source)
    source = _strip_text_wrappers(source)
    source = _normalize_space(source.replace("$", " ").replace("{", " ").replace("}", " ")).strip(" .,:;")
    if source.startswith("(") and source.endswith(")") and re.fullmatch(r"[A-Za-z]", source[1:-1].strip()):
        source = source[1:-1].strip()
    return source.casefold() or "NULL"


def _canonicalize_numeric(text: str) -> str:
    source = str(text)
    boxed = _extract_last_boxed(source)
    if boxed is not None:
        source = boxed
    source = _extract_anchor_tail(source)
    source = _strip_math_wrappers(source)
    if "####" in source:
        source = source.split("####", 1)[1].replace(",", "").strip()
    numbers = NUMBER_RE.findall(source.replace(",", ""))
    return numbers[-1] if numbers else "NULL"


def parse_gold_answer(
    text: str | None,
    *,
    verifier: str | None = None,
    dataset_name: str | None = None,
) -> str:
    if text is None:
        return "NULL"
    verifier_name = verifier or infer_answer_verifier(dataset_name=dataset_name, answer_text=str(text))
    if verifier_name == "symbolic_math":
        return _canonicalize_symbolic(text)
    if verifier_name == "exact_text":
        return _canonicalize_exact_text(text)
    text = str(text)
    if "####" in text:
        return text.split("####", 1)[1].replace(",", "").strip()
    return _canonicalize_numeric(text)


def parse_final_answer(
    text: str | None,
    *,
    verifier: str | None = None,
    dataset_name: str | None = None,
) -> str:
    if text is None:
        return "NULL"
    verifier_name = verifier or infer_answer_verifier(dataset_name=dataset_name, answer_text=str(text))
    source = _truncate_followup_turns(str(text))
    if verifier_name == "symbolic_math":
        return _canonicalize_symbolic(source)
    if verifier_name == "exact_text":
        return _canonicalize_exact_text(source)
    return _canonicalize_numeric(source)


def _maybe_float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(str(text).replace(",", "").strip())
    except Exception:
        return None


def _sympy_equal(a: str, b: str) -> bool:
    if sympy is None or sympify is None or simplify is None:
        return False
    left = _strip_outer_parens(_canonicalize_symbolic(a))
    right = _strip_outer_parens(_canonicalize_symbolic(b))
    if left == right:
        return True

    left_parts = _top_level_parts(left)
    right_parts = _top_level_parts(right)
    if len(left_parts) > 1 or len(right_parts) > 1:
        if len(left_parts) != len(right_parts):
            return False
        return all(_sympy_equal(lp, rp) for lp, rp in zip(left_parts, right_parts))

    try:
        left_expr = sympify(left, evaluate=True)
        right_expr = sympify(right, evaluate=True)
    except Exception:
        return False

    try:
        if isinstance(left_expr, tuple) or isinstance(right_expr, tuple):
            left_seq = list(left_expr) if isinstance(left_expr, tuple) else [left_expr]
            right_seq = list(right_expr) if isinstance(right_expr, tuple) else [right_expr]
            if len(left_seq) != len(right_seq):
                return False
            return all(simplify(lhs - rhs) == 0 for lhs, rhs in zip(left_seq, right_seq))
        return bool(simplify(left_expr - right_expr) == 0)
    except Exception:
        return False


def answers_equivalent(
    a: str | None,
    b: str | None,
    *,
    verifier: str | None = None,
    dataset_name: str | None = None,
    eps: float = 1e-6,
) -> bool:
    if a is None or b is None:
        return False
    verifier_name = verifier or infer_answer_verifier(dataset_name=dataset_name, answer_text=f"{a} {b}")
    if _normalize_space(str(a)) == _normalize_space(str(b)):
        return True
    if verifier_name == "exact_text":
        return _canonicalize_exact_text(a) == _canonicalize_exact_text(b)

    left_num = _maybe_float(parse_gold_answer(str(a), verifier="numeric"))
    right_num = _maybe_float(parse_gold_answer(str(b), verifier="numeric"))
    if left_num is not None and right_num is not None:
        return abs(left_num - right_num) <= eps

    if verifier_name == "symbolic_math" or _contains_symbolic_marker(f"{a} {b}"):
        return _sympy_equal(str(a), str(b))
    return False


def numeric_equal(
    a: str | None,
    b: str | None,
    eps: float = 1e-6,
    *,
    verifier: str | None = None,
    dataset_name: str | None = None,
) -> bool:
    return answers_equivalent(a, b, eps=eps, verifier=verifier, dataset_name=dataset_name)


def first_digit_token(answer: str) -> str | None:
    m = re.search(r"\d", str(answer))
    return m.group(0) if m else None


def classify_error_type(
    pred: str,
    gold: str,
    response: str,
    *,
    verifier: str | None = None,
    dataset_name: str | None = None,
) -> str:
    verifier_name = verifier or infer_answer_verifier(dataset_name=dataset_name, answer_text=f"{pred} {gold}")
    if pred == "NULL" or not str(pred).strip():
        return "E1_format"
    if answers_equivalent(pred, gold, verifier=verifier_name, dataset_name=dataset_name):
        return "OK"

    p = _maybe_float(pred)
    g = _maybe_float(gold)
    if p is not None and g is not None:
        if abs(p - g) <= max(1.0, 0.05 * max(1.0, abs(g))):
            return "E2_arithmetic"
        clean_response = _truncate_followup_turns(response)
        numbers_in_reasoning = NUMBER_RE.findall(clean_response.replace(",", ""))
        if str(gold) not in numbers_in_reasoning and len(numbers_in_reasoning) > 0:
            return "E3_drift"
        return "E4_other"

    if verifier_name in {"symbolic_math", "exact_text"}:
        return "E4_other"
    return "E3_drift"


def margin_from_logits(logits: np.ndarray) -> float:
    if logits.ndim != 1:
        raise ValueError("Expected 1D logits")
    top2 = np.partition(logits, -2)[-2:]
    return float(top2.max() - top2.min())


def entropy_from_logits(logits: np.ndarray) -> float:
    x = logits - np.max(logits)
    e = np.exp(x)
    p = e / np.sum(e)
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    if len(y_true) == 0:
        return 0.0
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        left, right = bins[i], bins[i + 1]
        mask = (y_prob >= left) & (y_prob < right if i < n_bins - 1 else y_prob <= right)
        if not np.any(mask):
            continue
        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += (np.sum(mask) / len(y_true)) * abs(acc - conf)
    return float(ece)


def calibration_curve_points(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, counts = [], [], []
    for i in range(n_bins):
        left, right = bins[i], bins[i + 1]
        mask = (y_prob >= left) & (y_prob < right if i < n_bins - 1 else y_prob <= right)
        if not np.any(mask):
            continue
        xs.append(float(np.mean(y_prob[mask])))
        ys.append(float(np.mean(y_true[mask])))
        counts.append(int(np.sum(mask)))
    return {"confidence": xs, "accuracy": ys, "count": counts}


def bootstrap_ci(values: Iterable[float], iters: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(iters):
        idx = rng.integers(0, len(arr), len(arr))
        stats.append(float(np.mean(arr[idx])))
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return (lo, hi)


def safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default
