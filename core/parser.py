"""LaTeX sanitization and SymPy expression parsing."""

from __future__ import annotations

import math
import re
from typing import Literal

import sympy
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational

from core.exceptions import LatexParseError

# Canonical real variable used throughout the mathematical engine.
X_SYMBOL = sympy.Symbol("x", real=True)

_DISPLAY_TOKENS = (
    r"\displaystyle",
    r"\textstyle",
    r"\scriptstyle",
    r"\scriptscriptstyle",
    r"\left",
    r"\right",
    r"\bigl",
    r"\bigr",
    r"\Bigl",
    r"\Bigr",
    r"\biggl",
    r"\biggr",
    r"\Biggl",
    r"\Biggr",
    r"\big",
    r"\Big",
    r"\bigg",
    r"\Bigg",
    r"\qquad",
    r"\quad",
    r"\,",
    r"\;",
    r"\:",
    r"\!",
)

_LEADING_ASSIGNMENT_RE = re.compile(
    r"^\s*(?:[a-zA-Z]\s*\(\s*[a-zA-Z]\s*\)|[a-zA-Z])\s*=\s*"
)

_OPERATORNAME_RE = re.compile(
    r"\\operatorname\*?\s*\{\s*([a-zA-Z]+)\s*\}"
)


def _replace_abs_macro(text: str) -> str:
    """Replace ``\\abs{...}`` macros with ``|...|`` handling nested braces."""
    marker = r"\abs{"
    while marker in text:
        start = text.find(marker)
        depth = 0
        end = -1
        for idx in range(start + len(marker) - 1, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        if end == -1:
            raise LatexParseError("Unmatched brace inside \\abs{...}.")
        inner = text[start + len(marker) : end]
        text = text[:start] + f"|{inner}|" + text[end + 1 :]
    return text


def sanitize_latex(raw: str) -> str:
    """Strip wrappers, assignment prefixes, and display-only LaTeX tokens."""
    if not isinstance(raw, str):
        raise LatexParseError("LaTeX input must be a string.")

    text = raw.strip()
    if not text:
        raise LatexParseError("LaTeX expression cannot be empty.")

    # Iteratively strip outer math mode wrappers: $$...$$, $...$, \[...\], \(...\)
    changed = True
    while changed:
        changed = False
        text = text.strip()
        if len(text) >= 4 and text.startswith("$$") and text.endswith("$$"):
            text = text[2:-2]
            changed = True
        elif len(text) >= 2 and text.startswith("$") and text.endswith("$"):
            text = text[1:-1]
            changed = True
        elif len(text) >= 4 and text.startswith(r"\[") and text.endswith(r"\]"):
            text = text[2:-2]
            changed = True
        elif len(text) >= 4 and text.startswith(r"\(") and text.endswith(r"\)"):
            text = text[2:-2]
            changed = True

    text = text.strip()

    # Strip leading function or equation prefix such as f(x) =, g(x) =, y =
    text = _LEADING_ASSIGNMENT_RE.sub("", text, count=1).strip()

    # Remove display-only LaTeX formatting commands
    for token in _DISPLAY_TOKENS:
        text = text.replace(token, " ")

    # Normalize \mathrm{e}, \text{e}, \operatorname{sin}, \abs{...}
    text = re.sub(r"\\(?:mathrm|text|mathbf)\s*\{\s*e\s*\}", "e", text)
    text = _OPERATORNAME_RE.sub(r"\\\1", text)
    text = _replace_abs_macro(text)
    text = text.replace("~", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        raise LatexParseError("LaTeX expression is empty after removing formatting tokens.")

    if "=" in text:
        raise LatexParseError(
            f"Unexpected '=' inside expression '{text}'. Enter only the right-hand expression (e.g., x^2)."
        )

    return text


def _check_balanced_delimiters(text: str) -> None:
    """Validate basic delimiter balance to fail fast on malformed LaTeX."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    stack: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            # Skip escaped braces \{ or \}
            i += 2
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                raise LatexParseError(f"Unbalanced delimiter '{ch}' in LaTeX expression '{text}'.")
            stack.pop()
        i += 1
    if stack:
        raise LatexParseError(f"Unclosed delimiter (expected '{stack[-1]}') in LaTeX expression '{text}'.")


def _parse_raw_to_sympy(cleaned: str) -> sympy.Expr:
    """Parse cleaned LaTeX using latex2sympy2_extended, with SymPy Lark fallback."""
    errors: list[str] = []

    # Primary parser: latex2sympy2_extended
    try:
        from latex2sympy2_extended import latex2sympy

        parsed = latex2sympy(cleaned)
        if isinstance(parsed, sympy.Expr):
            return parsed
        errors.append(f"latex2sympy2_extended returned non-expression type {type(parsed).__name__}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"latex2sympy2_extended: {exc}")

    # Secondary fallback: SymPy's built-in Lark LaTeX parser
    try:
        from sympy.parsing.latex import parse_latex

        parsed = parse_latex(cleaned, backend="lark")
        if isinstance(parsed, sympy.Expr):
            return parsed
        errors.append(f"sympy lark returned non-expression type {type(parsed).__name__}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"sympy lark: {exc}")

    detail = "; ".join(errors)
    raise LatexParseError(f"Could not parse LaTeX '{cleaned}'. ({detail})")


def _normalize_constants_and_variable(expr: sympy.Expr, cleaned: str) -> sympy.Expr:
    """Normalize mathematical constants and validate at most one real variable."""
    # Reject relational expressions, matrices, tuples, etc.
    if not isinstance(expr, sympy.Expr) or isinstance(expr, Relational):
        raise LatexParseError(f"Parsed result for '{cleaned}' is not a valid scalar expression.")

    # Reject unknown/misspelled functions parsed as AppliedUndef
    undef_funcs = expr.atoms(AppliedUndef)
    if undef_funcs:
        names = ", ".join(sorted(str(f.func) for f in undef_funcs))
        raise LatexParseError(
            f"Unrecognized function(s) ({names}) in LaTeX expression '{cleaned}'."
        )

    # Normalize Euler's number e and pi if parser left them as plain Symbols
    subs_map: dict[sympy.Symbol, sympy.Expr] = {}
    for sym in list(expr.free_symbols):
        if sym.name == "e":
            subs_map[sym] = sympy.E
        elif sym.name in ("pi", "π"):
            subs_map[sym] = sympy.pi
    if subs_map:
        expr = expr.subs(subs_map)

    # Reject explicit imaginary unit
    if expr.has(sympy.I):
        raise LatexParseError(f"Complex expressions containing 'i' are not supported: '{cleaned}'.")

    free_syms = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(free_syms) > 1:
        names = ", ".join(s.name for s in free_syms)
        raise LatexParseError(
            f"Expression '{cleaned}' contains multiple variables ({names}); at most one variable is allowed."
        )

    if len(free_syms) == 1:
        expr = expr.subs(free_syms[0], X_SYMBOL)

    return expr


def parse_latex_expr(raw: str) -> tuple[sympy.Expr, str]:
    """Parse a LaTeX function string into a normalized SymPy expression.

    Returns ``(sympy_expr, cleaned_latex)`` where any single free variable has
    been normalized to ``X_SYMBOL`` (``Symbol("x", real=True)``).
    """
    cleaned = sanitize_latex(raw)
    _check_balanced_delimiters(cleaned)
    expr = _parse_raw_to_sympy(cleaned)
    expr = _normalize_constants_and_variable(expr, cleaned)
    return expr, cleaned


def parse_latex_constant(raw: str) -> sympy.Expr:
    """Parse a LaTeX string representing a finite real constant (e.g., ``\\pi/2``)."""
    expr, cleaned = parse_latex_expr(raw)
    if expr.free_symbols:
        names = ", ".join(sorted(s.name for s in expr.free_symbols))
        raise LatexParseError(
            f"Expected a constant value, but '{cleaned}' contains variable(s): {names}."
        )

    try:
        numeric = complex(sympy.N(expr, 30))
    except Exception as exc:  # noqa: BLE001
        raise LatexParseError(f"Constant '{cleaned}' could not be evaluated numerically.") from exc

    if abs(numeric.imag) > 1e-10 or not math.isfinite(numeric.real):
        raise LatexParseError(f"Constant '{cleaned}' must evaluate to a finite real number.")

    return expr


def parse_axis(axis_str: str) -> tuple[Literal["horizontal", "vertical"], sympy.Expr]:
    """Parse an axis specification such as ``y=0``, ``y=-1``, ``x=\\pi/2``, or ``x-axis``."""
    if not isinstance(axis_str, str) or not axis_str.strip():
        raise LatexParseError("Axis of revolution cannot be empty.")

    cleaned = axis_str.strip()
    # Strip optional outer $ wrappers
    if len(cleaned) >= 2 and cleaned.startswith("$") and cleaned.endswith("$"):
        cleaned = cleaned[1:-1].strip()

    lowered = cleaned.lower().replace(" ", "")
    if lowered in ("x-axis", "xaxis"):
        return "horizontal", sympy.Integer(0)
    if lowered in ("y-axis", "yaxis"):
        return "vertical", sympy.Integer(0)

    match = re.match(r"^\s*([xyXY])\s*=\s*(.+)$", cleaned)
    if not match:
        raise LatexParseError(
            f"Invalid axis '{axis_str}'. Expected 'y = c', 'x = c', 'x-axis', or 'y-axis'."
        )

    axis_var = match.group(1).lower()
    rhs = match.group(2).strip()
    axis_val = parse_latex_constant(rhs)
    axis_type: Literal["horizontal", "vertical"] = "horizontal" if axis_var == "y" else "vertical"
    return axis_type, axis_val
