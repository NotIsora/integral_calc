"""All-in-One Solid of Revolution Volume Calculator.

Self-contained single-file Python application bundling:
- Pure LaTeX sanitization & SymPy parsing
- Symbolic & numerical (Brent's method) intersection root-finding
- Interval splitting, Washer/Disk/Envelope & Cylindrical Shell integration
- Windows-safe timed SymPy worker subprocess (--_worker) with scipy.integrate.quad fallback
- Interactive Plotly 2D/3D visualizations & Matplotlib PNG export
- CLI (flag mode, interactive prompt loop, JSON output, --gui launcher)
- Streamlit Web GUI (Desmos-style expression cards, equal-height KPI cards, 2D/3D charts)

Usage:
  Interactive CLI : python solid_of_revolution.py
  Flag CLI        : python solid_of_revolution.py --f "x^2" --g "\\sqrt{x}"
  Web GUI         : python solid_of_revolution.py --gui
                    (or: streamlit run solid_of_revolution.py)
"""

from __future__ import annotations

import argparse
import atexit
import base64
import json
import math
import pickle
import queue
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import plotly.graph_objects as go
import sympy
from scipy import integrate as sp_integrate
from scipy import optimize
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational


# =============================================================================
# Exceptions
# =============================================================================


class CalculatorError(Exception):
    """Base class for all calculator domain errors."""


class LatexParseError(CalculatorError):
    """Raised when a LaTeX expression, bound, or axis cannot be parsed or validated."""


class BoundResolutionError(CalculatorError):
    """Raised when integration bounds cannot be resolved or are invalid."""


class InsufficientIntersectionsError(BoundResolutionError):
    """Raised when auto-detection finds fewer than two real intersections."""


class DomainError(CalculatorError):
    """Raised when functions are undefined, non-real, or divergent over the interval."""


# =============================================================================
# Windows-Safe Timed SymPy Subprocess Worker
# =============================================================================


def _run_worker_stdio() -> None:
    """Persistent child-process loop handling timed SymPy jobs over stdio."""
    from sympy.calculus.util import singularities

    ready_encoded = base64.b64encode(pickle.dumps(("ready", None))).decode("ascii")
    sys.stdout.write(ready_encoded + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            task = pickle.loads(base64.b64decode(line.encode("ascii")))
        except Exception as exc:  # noqa: BLE001
            resp = ("error", f"IPC decode error: {exc}")
            sys.stdout.write(base64.b64encode(pickle.dumps(resp)).decode("ascii") + "\n")
            sys.stdout.flush()
            continue

        if task is None:
            break

        op, payload = task
        try:
            if op == "solveset":
                expr, sym, domain = payload
                res = sympy.solveset(expr, sym, domain=domain)
                resp = ("ok", res)
            elif op == "integrate":
                integrand, sym, a, b = payload
                res = sympy.integrate(integrand, (sym, a, b))
                resp = ("ok", res)
            elif op == "singularities":
                expr, sym, domain = payload
                res = singularities(expr, sym, domain)
                resp = ("ok", res)
            else:
                resp = ("error", f"Unknown operation: {op}")
        except Exception as exc:  # noqa: BLE001
            resp = ("error", f"{type(exc).__name__}: {exc}")

        encoded = base64.b64encode(pickle.dumps(resp)).decode("ascii")
        sys.stdout.write(encoded + "\n")
        sys.stdout.flush()


class _TimedSymPyWorker:
    """Thread-safe manager around a single reusable subprocess SymPy worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._resp_q: queue.Queue[tuple[str, Any]] | None = None
        self._reader_thread: threading.Thread | None = None

    def _reader_loop(self, stdout: Any, out_q: queue.Queue[tuple[str, Any]]) -> None:
        try:
            for line in stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = pickle.loads(base64.b64decode(stripped.encode("ascii")))
                    out_q.put(msg)
                except Exception as exc:  # noqa: BLE001
                    out_q.put(("error", f"Worker decode error: {exc}"))
        except Exception:  # noqa: BLE001
            pass

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._cleanup_unlocked()
        self._resp_q = queue.Queue()
        script_path = str(Path(__file__).resolve())
        self._proc = subprocess.Popen(
            [sys.executable, script_path, "--_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(self._proc.stdout, self._resp_q),
            daemon=True,
        )
        self._reader_thread.start()
        try:
            status, _ = self._resp_q.get(timeout=15.0)
            if status != "ready":
                raise RuntimeError(f"Unexpected SymPy worker startup status: {status!r}")
        except Exception:  # noqa: BLE001
            self._cleanup_unlocked()
            raise

    def _cleanup_unlocked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:  # noqa: BLE001
                        pass
            self._proc = None
        self._resp_q = None
        self._reader_thread = None

    def run(self, op: str, payload: tuple[Any, ...], timeout: float) -> tuple[str, Any]:
        """Run a symbolic op with a hard timeout."""
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None and self._resp_q is not None
            try:
                encoded = base64.b64encode(pickle.dumps((op, payload))).decode("ascii")
                self._proc.stdin.write(encoded + "\n")
                self._proc.stdin.flush()
                status, value = self._resp_q.get(timeout=timeout)
                return status, value
            except queue.Empty:
                self._cleanup_unlocked()
                return "timeout", None
            except Exception as exc:  # noqa: BLE001
                self._cleanup_unlocked()
                return "error", str(exc)

    def shutdown(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    encoded = base64.b64encode(pickle.dumps(None)).decode("ascii")
                    self._proc.stdin.write(encoded + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=0.5)
                except Exception:  # noqa: BLE001
                    pass
            self._cleanup_unlocked()


_WORKER = _TimedSymPyWorker()
atexit.register(_WORKER.shutdown)


def _run_timed_sympy(op: str, payload: tuple[Any, ...], timeout: float = 4.0) -> tuple[str, Any]:
    return _WORKER.run(op, payload, timeout=timeout)


# =============================================================================
# Pure LaTeX Parser & Sanitizer
# =============================================================================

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
    text = _LEADING_ASSIGNMENT_RE.sub("", text, count=1).strip()

    for token in _DISPLAY_TOKENS:
        text = text.replace(token, " ")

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

    try:
        from latex2sympy2_extended import latex2sympy

        parsed = latex2sympy(cleaned)
        if isinstance(parsed, sympy.Expr):
            return parsed
        errors.append(f"latex2sympy2_extended returned non-expression type {type(parsed).__name__}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"latex2sympy2_extended: {exc}")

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
    if not isinstance(expr, sympy.Expr) or isinstance(expr, Relational):
        raise LatexParseError(f"Parsed result for '{cleaned}' is not a valid scalar expression.")

    undef_funcs = expr.atoms(AppliedUndef)
    if undef_funcs:
        names = ", ".join(sorted(str(f.func) for f in undef_funcs))
        raise LatexParseError(
            f"Unrecognized function(s) ({names}) in LaTeX expression '{cleaned}'."
        )

    subs_map: dict[sympy.Symbol, sympy.Expr] = {}
    for sym in list(expr.free_symbols):
        if sym.name == "e":
            subs_map[sym] = sympy.E
        elif sym.name in ("pi", "π"):
            subs_map[sym] = sympy.pi
    if subs_map:
        expr = expr.subs(subs_map)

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
    """Parse a pure LaTeX function string into a normalized SymPy expression."""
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


# =============================================================================
# Bounds & Intersection Root-Finding
# =============================================================================


@dataclass
class BoundResolution:
    """Resolved integration bounds and intersection metadata."""

    mode: Literal["explicit", "auto"]
    all_roots: list[sympy.Expr]
    intervals: list[tuple[sympy.Expr, sympy.Expr]]
    selected_intervals: list[tuple[sympy.Expr, sympy.Expr]]
    used_numerical_fallback: bool = False
    warnings: list[str] = field(default_factory=list)


def expr_to_float(expr: sympy.Expr) -> float:
    """Evaluate a real constant SymPy expression to a finite Python float."""
    val = complex(sympy.N(expr, 30))
    if abs(val.imag) > 1e-8 or not math.isfinite(val.real):
        raise ValueError(f"Expression {expr!r} does not evaluate to a finite real number.")
    return float(val.real)


def is_exact_symbolic(expr: sympy.Expr) -> bool:
    """Return True if ``expr`` does not contain floating-point approximations."""
    return not expr.has(sympy.Float)


def make_real_evaluators(
    expr: sympy.Expr,
) -> tuple[Callable[[float], float], Callable[[np.ndarray], np.ndarray]]:
    """Build scalar and vectorized real-valued evaluators for ``expr(x)``."""
    try:
        raw_fn = sympy.lambdify(X_SYMBOL, expr, modules=["numpy"])
        with np.errstate(all="ignore"):
            _ = raw_fn(np.array([0.5], dtype=float))
        use_numpy = True
    except Exception:  # noqa: BLE001
        raw_fn = None
        use_numpy = False

    def eval_scalar(x_val: float) -> float:
        if use_numpy and raw_fn is not None:
            try:
                with np.errstate(all="ignore"):
                    out = raw_fn(float(x_val))
                if np.iscomplexobj(out):
                    c = complex(out)
                    if abs(c.imag) > 1e-10:
                        return float("nan")
                    val = float(c.real)
                else:
                    val = float(out)
                return val if math.isfinite(val) else float("nan")
            except Exception:  # noqa: BLE001
                pass
        try:
            c = complex(sympy.N(expr.subs(X_SYMBOL, float(x_val)), 20))
            if abs(c.imag) > 1e-10 or not math.isfinite(c.real):
                return float("nan")
            return float(c.real)
        except Exception:  # noqa: BLE001
            return float("nan")

    def eval_array(xs: np.ndarray) -> np.ndarray:
        xs_arr = np.asarray(xs, dtype=float)
        if use_numpy and raw_fn is not None:
            try:
                with np.errstate(all="ignore"):
                    out = raw_fn(xs_arr)
                if np.ndim(out) == 0:
                    c = complex(out)
                    fill = float(c.real) if (abs(c.imag) <= 1e-10 and math.isfinite(c.real)) else float("nan")
                    return np.full(xs_arr.shape, fill, dtype=float)
                out_arr = np.asarray(out)
                if np.iscomplexobj(out_arr):
                    result = np.where(np.abs(out_arr.imag) <= 1e-10, out_arr.real, np.nan).astype(float)
                else:
                    result = out_arr.astype(float)
                result[~np.isfinite(result)] = np.nan
                return result
            except Exception:  # noqa: BLE001
                pass
        return np.array([eval_scalar(float(v)) for v in xs_arr], dtype=float)

    return eval_scalar, eval_array


def _unpack_finite_set(sol_set: sympy.Set) -> list[sympy.Expr] | None:
    if sol_set is sympy.EmptySet:
        return []
    if isinstance(sol_set, sympy.FiniteSet):
        return list(sol_set)
    if isinstance(sol_set, sympy.Union):
        items: list[sympy.Expr] = []
        for arg in sol_set.args:
            sub = _unpack_finite_set(arg)
            if sub is None:
                return None
            items.extend(sub)
        return items
    return None


def _has_infinite_solutions(sol_set: sympy.Set) -> bool:
    """Return True when ``sol_set`` provably represents infinitely many real solutions."""
    if sol_set is sympy.S.Reals or isinstance(sol_set, sympy.ImageSet):
        return True
    if isinstance(sol_set, sympy.Interval):
        return sol_set.start != sol_set.end
    if isinstance(sol_set, sympy.Union):
        return any(_has_infinite_solutions(arg) for arg in sol_set.args)
    return False


def _deduplicate_roots(roots: list[sympy.Expr], tol: float = 1e-6) -> list[sympy.Expr]:
    valued: list[tuple[float, sympy.Expr]] = []
    for r in roots:
        try:
            rf = expr_to_float(r)
        except ValueError:
            continue
        valued.append((rf, r))
    valued.sort(key=lambda pair: pair[0])

    deduped: list[tuple[float, sympy.Expr]] = []
    for rf, r in valued:
        if not deduped or abs(rf - deduped[-1][0]) > tol:
            deduped.append((rf, r))
        else:
            prev_f, prev_r = deduped[-1]
            if not is_exact_symbolic(prev_r) and is_exact_symbolic(r):
                deduped[-1] = (rf, r)
    return [r for _, r in deduped]


def _is_valid_root(
    r_float: float,
    eval_scalar: Callable[[float], float],
    residual_tol: float = 1e-6,
) -> bool:
    val = eval_scalar(r_float)
    if not math.isfinite(val) or abs(val) > residual_tol:
        return False
    eps = 1e-6 * max(1.0, abs(r_float))
    left = eval_scalar(r_float - eps)
    right = eval_scalar(r_float + eps)
    finite_neighbors = [v for v in (left, right) if math.isfinite(v)]
    if finite_neighbors and all(abs(v) > 1e4 for v in finite_neighbors):
        return False
    return True


def _bisect_domain_boundary(
    x_nan: float,
    x_ok: float,
    eval_scalar: Callable[[float], float],
    steps: int = 50,
) -> float:
    lo, hi = x_nan, x_ok
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if math.isfinite(eval_scalar(mid)):
            hi = mid
        else:
            lo = mid
    return hi


def _find_roots_numerically(
    expr: sympy.Expr,
    lo: float,
    hi: float,
) -> list[sympy.Expr]:
    eval_scalar, eval_array = make_real_evaluators(expr)

    grids = [np.linspace(lo, hi, 4001)]
    inner_lo = max(lo, -10.0)
    inner_hi = min(hi, 10.0)
    if inner_lo < inner_hi:
        grids.append(np.linspace(inner_lo, inner_hi, 2001))
    if lo <= 0.0 <= hi:
        grids.append(np.array([0.0]))
    xs = np.unique(np.concatenate(grids))
    ys = eval_array(xs)

    candidates: list[float] = []

    finite_mask = np.isfinite(ys)
    if np.any(finite_mask) and np.all(np.abs(ys[finite_mask]) < 1e-11):
        return []
    near_zero_idx = np.where(finite_mask & (np.abs(ys) < 1e-9))[0]
    for idx in near_zero_idx:
        candidates.append(float(xs[idx]))

    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        x0, x1 = float(xs[i]), float(xs[i + 1])

        if math.isfinite(y0) and math.isfinite(y1):
            if y0 * y1 < 0.0:
                try:
                    root = optimize.brentq(eval_scalar, x0, x1, xtol=1e-12, rtol=1e-12, maxiter=100)
                    candidates.append(float(root))
                except (ValueError, RuntimeError):
                    pass
        elif math.isfinite(y0) != math.isfinite(y1):
            boundary = (
                _bisect_domain_boundary(x0, x1, eval_scalar)
                if not math.isfinite(y0)
                else _bisect_domain_boundary(x1, x0, eval_scalar)
            )
            if _is_valid_root(boundary, eval_scalar, residual_tol=1e-5):
                candidates.append(boundary)

    abs_y = np.abs(ys)
    for i in range(1, len(xs) - 1):
        if (
            math.isfinite(abs_y[i - 1])
            and math.isfinite(abs_y[i])
            and math.isfinite(abs_y[i + 1])
            and abs_y[i] < 1e-2
            and abs_y[i] <= abs_y[i - 1]
            and abs_y[i] <= abs_y[i + 1]
            and (abs_y[i] < abs_y[i - 1] or abs_y[i] < abs_y[i + 1])
        ):
            try:
                res = optimize.minimize_scalar(
                    lambda t: abs(eval_scalar(float(t))),
                    bounds=(float(xs[i - 1]), float(xs[i + 1])),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                if res.success and abs(eval_scalar(float(res.x))) < 1e-6:
                    candidates.append(float(res.x))
            except Exception:  # noqa: BLE001
                pass

    roots: list[sympy.Expr] = []
    for cand in candidates:
        if cand < lo - 1e-9 or cand > hi + 1e-9:
            continue
        if not _is_valid_root(cand, eval_scalar, residual_tol=1e-5):
            continue
        if abs(cand) < 1e-10 and _is_valid_root(0.0, eval_scalar, residual_tol=1e-10):
            roots.append(sympy.Integer(0))
        else:
            roots.append(sympy.Float(cand, 15))

    return _deduplicate_roots(roots, tol=1e-6)


def find_real_roots(
    expr: sympy.Expr,
    search_range: tuple[float, float] = (-50.0, 50.0),
    timeout: float = 4.0,
    restrict_to: tuple[sympy.Expr, sympy.Expr] | None = None,
) -> tuple[list[sympy.Expr], bool, list[str]]:
    """Find real roots of ``expr(x) = 0`` using symbolic-first with numerical fallback."""
    warnings: list[str] = []

    if expr.free_symbols == set():
        return [], False, warnings

    if restrict_to is not None:
        lo_expr, hi_expr = restrict_to
        lo_f, hi_f = expr_to_float(lo_expr), expr_to_float(hi_expr)
        domain: sympy.Set = sympy.Interval(lo_expr, hi_expr)
    else:
        lo_f, hi_f = float(search_range[0]), float(search_range[1])
        domain = sympy.S.Reals

    status, sol_set = _run_timed_sympy("solveset", (expr, X_SYMBOL, domain), timeout=timeout)

    if status == "ok" and sol_set is not None:
        if restrict_to is None and _has_infinite_solutions(sol_set):
            raise InsufficientIntersectionsError(
                "f(x) and g(x) have infinitely many intersections over the real line; "
                "no unique finite enclosed region exists. Please supply explicit bounds [a, b]."
            )
        if restrict_to is not None and isinstance(sol_set, sympy.Interval):
            return [], False, warnings
        raw_roots = _unpack_finite_set(sol_set)
        if raw_roots is not None:
            eval_scalar, _ = make_real_evaluators(expr)
            verified: list[sympy.Expr] = []
            for r in raw_roots:
                try:
                    rf = expr_to_float(r)
                except ValueError:
                    continue
                if restrict_to is not None and (rf < lo_f - 1e-9 or rf > hi_f + 1e-9):
                    continue
                if _is_valid_root(rf, eval_scalar, residual_tol=1e-5):
                    verified.append(sympy.simplify(r))
            return _deduplicate_roots(verified), False, warnings
    elif status == "timeout":
        warnings.append(
            f"Symbolic root-finding timed out after {timeout:.1f}s; fell back to numerical root-finding on [{lo_f:g}, {hi_f:g}]."
        )

    if not warnings:
        warnings.append(
            f"Used numerical root-finding (grid sampling + Brent's method) on [{lo_f:g}, {hi_f:g}]."
        )
    num_roots = _find_roots_numerically(expr, lo_f, hi_f)
    return num_roots, True, warnings


def resolve_bounds(
    f: sympy.Expr,
    g: sympy.Expr,
    a: sympy.Expr | None = None,
    b: sympy.Expr | None = None,
    search_range: tuple[float, float] = (-50.0, 50.0),
    interval_index: int | None = None,
    timeout: float = 4.0,
) -> BoundResolution:
    """Resolve integration bounds explicitly or by finding intersections of ``f`` and ``g``."""
    if (a is None) != (b is None):
        raise BoundResolutionError(
            "Both lower bound 'a' and upper bound 'b' must be supplied together, or both omitted for auto-detection."
        )

    if a is not None and b is not None:
        try:
            a_f = expr_to_float(a)
            b_f = expr_to_float(b)
        except ValueError as exc:
            raise BoundResolutionError(f"Invalid bounds: {exc}") from exc

        if a_f >= b_f:
            raise BoundResolutionError(
                f"Lower bound a ({a_f:g}) must be strictly less than upper bound b ({b_f:g})."
            )
        return BoundResolution(
            mode="explicit",
            all_roots=[a, b],
            intervals=[(a, b)],
            selected_intervals=[(a, b)],
            used_numerical_fallback=False,
        )

    if search_range[0] >= search_range[1]:
        raise BoundResolutionError("Search range lower limit must be strictly less than upper limit.")

    diff = f - g
    try:
        if sympy.simplify(diff) == 0:
            raise InsufficientIntersectionsError(
                "f(x) and g(x) are identical everywhere; no finite enclosed region exists."
            )
    except InsufficientIntersectionsError:
        raise
    except Exception:  # noqa: BLE001
        pass

    roots, used_numeric, warnings = find_real_roots(
        diff,
        search_range=search_range,
        timeout=timeout,
    )

    if len(roots) < 2:
        if len(roots) == 0:
            msg = (
                f"No real intersections found between f(x) and g(x) on [{search_range[0]:g}, {search_range[1]:g}]. "
                "Please enter explicit bounds [a, b]."
            )
        else:
            r0 = expr_to_float(roots[0])
            msg = (
                f"Only 1 real intersection found (x = {r0:.6g}); at least 2 intersections are required "
                "to enclose a finite region. Please enter explicit bounds [a, b]."
            )
        raise InsufficientIntersectionsError(msg)

    intervals = [(roots[i], roots[i + 1]) for i in range(len(roots) - 1)]

    if interval_index is not None:
        if not (0 <= interval_index < len(intervals)):
            raise BoundResolutionError(
                f"Selected interval index {interval_index} is out of range (found {len(intervals)} sub-interval(s))."
            )
        selected = [intervals[interval_index]]
    else:
        selected = list(intervals)

    return BoundResolution(
        mode="auto",
        all_roots=roots,
        intervals=intervals,
        selected_intervals=selected,
        used_numerical_fallback=used_numeric,
        warnings=warnings,
    )


# =============================================================================
# Volume Integration Engine
# =============================================================================


@dataclass
class SubIntervalResult:
    """Computed integral and metadata for a single atomic sub-interval."""

    start: sympy.Expr
    end: sympy.Expr
    start_float: float
    end_float: float
    integrand_expr: sympy.Expr
    integral_latex: str
    exact_volume: sympy.Expr | None
    exact_volume_latex: str | None
    numeric_volume: float
    numeric_error: float
    method: Literal["washer", "disk", "envelope", "shell"]
    used_numerical_fallback: bool
    axis_crossing: bool


@dataclass
class VolumeResult:
    """Complete structured output from the solid-of-revolution volume engine."""

    f_expr: sympy.Expr
    g_expr: sympy.Expr
    f_latex: str
    g_latex: str
    axis_type: Literal["horizontal", "vertical"]
    axis_val: sympy.Expr
    axis_label: str
    bounds: BoundResolution
    split_points: list[sympy.Expr]
    sub_intervals: list[SubIntervalResult]
    exact_volume: sympy.Expr | None
    exact_volume_latex: str | None
    numeric_volume: float
    numeric_error: float
    total_integral_latex: str
    used_numerical_fallback: bool
    warnings: list[str] = field(default_factory=list)


def _format_bound_latex(expr: sympy.Expr) -> str:
    if is_exact_symbolic(expr):
        return sympy.latex(expr)
    return f"{expr_to_float(expr):.6g}"


def _format_sub_integral_latex(
    integrand: sympy.Expr,
    start: sympy.Expr,
    end: sympy.Expr,
    axis_type: Literal["horizontal", "vertical"],
) -> str:
    a_tex = _format_bound_latex(start)
    b_tex = _format_bound_latex(end)
    if axis_type == "horizontal":
        body = sympy.simplify(integrand / sympy.pi)
        return rf"\pi \int_{{{a_tex}}}^{{{b_tex}}} \left({sympy.latex(body)}\right)\,dx"
    body = sympy.simplify(integrand / (2 * sympy.pi))
    return rf"2\pi \int_{{{a_tex}}}^{{{b_tex}}} \left({sympy.latex(body)}\right)\,dx"


def _detect_singularities(
    expr: sympy.Expr,
    lo_expr: sympy.Expr,
    hi_expr: sympy.Expr,
    timeout: float,
) -> list[float]:
    lo_f, hi_f = expr_to_float(lo_expr), expr_to_float(hi_expr)
    domain = sympy.Interval(lo_expr, hi_expr)
    found: list[float] = []

    status, sing_set = _run_timed_sympy("singularities", (expr, X_SYMBOL, domain), timeout=min(timeout, 2.0))
    if status == "ok" and sing_set is not None and sing_set is not sympy.EmptySet:
        if isinstance(sing_set, sympy.FiniteSet):
            for s in sing_set:
                try:
                    found.append(expr_to_float(s))
                except ValueError:
                    pass

    try:
        rewritten = expr.rewrite(sympy.sin, sympy.cos) if expr.has(sympy.tan, sympy.cot, sympy.sec, sympy.csc) else expr
        _, denom = sympy.fraction(sympy.together(rewritten))
        if denom != 1 and denom.free_symbols:
            denom_roots, _, _ = find_real_roots(
                denom,
                search_range=(lo_f, hi_f),
                timeout=min(timeout, 2.0),
                restrict_to=(lo_expr, hi_expr),
            )
            for r in denom_roots:
                try:
                    rf = expr_to_float(r)
                    if lo_f - 1e-9 <= rf <= hi_f + 1e-9:
                        found.append(rf)
                except ValueError:
                    pass
    except Exception:  # noqa: BLE001
        pass

    found.sort()
    deduped: list[float] = []
    for s in found:
        if not deduped or abs(s - deduped[-1]) > 1e-6:
            deduped.append(s)
    return deduped


def _is_non_integrable_pole(integrand: sympy.Expr, pole_x: float, lo_f: float, hi_f: float) -> bool:
    eval_scalar, _ = make_real_evaluators(integrand)
    for sign in (-1.0, 1.0):
        x_near_1 = pole_x + sign * 1e-4
        x_near_2 = pole_x + sign * 1e-6
        if not (lo_f <= x_near_1 <= hi_f and lo_f <= x_near_2 <= hi_f):
            continue
        v1 = abs(eval_scalar(x_near_1))
        v2 = abs(eval_scalar(x_near_2))
        if not math.isfinite(v2):
            return True
        if math.isfinite(v1) and v2 > 1e6 and (1e-6 * v2) >= 0.5 * (1e-4 * v1):
            return True
    return False


def _collect_interior_splits(
    f: sympy.Expr,
    g: sympy.Expr,
    lo_expr: sympy.Expr,
    hi_expr: sympy.Expr,
    axis_type: Literal["horizontal", "vertical"],
    axis_val: sympy.Expr,
    timeout: float,
) -> tuple[list[sympy.Expr], bool]:
    lo_f = expr_to_float(lo_expr)
    hi_f = expr_to_float(hi_expr)
    eps = 1e-7 * max(1.0, abs(hi_f - lo_f))

    targets: list[sympy.Expr] = [f - g]
    if axis_type == "horizontal":
        targets.extend([f - axis_val, g - axis_val, (f - axis_val) + (g - axis_val)])

    points: list[tuple[float, sympy.Expr]] = [(lo_f, lo_expr), (hi_f, hi_expr)]
    vertical_crosses = False

    if axis_type == "vertical":
        c_f = expr_to_float(axis_val)
        if lo_f + eps < c_f < hi_f - eps:
            points.append((c_f, axis_val))
            vertical_crosses = True

    for target in targets:
        if not target.free_symbols:
            continue
        try:
            if not sympy.trigsimp(target).free_symbols:
                continue
        except Exception:  # noqa: BLE001
            pass
        roots, _, _ = find_real_roots(
            target,
            search_range=(lo_f, hi_f),
            timeout=min(timeout, 3.0),
            restrict_to=(lo_expr, hi_expr),
        )
        for r in roots:
            try:
                rf = expr_to_float(r)
            except ValueError:
                continue
            if lo_f + eps < rf < hi_f - eps:
                points.append((rf, r))

    points.sort(key=lambda p: p[0])

    deduped: list[tuple[float, sympy.Expr]] = []
    for pf, pe in points:
        if not deduped or abs(pf - deduped[-1][0]) > eps:
            deduped.append((pf, pe))
        else:
            if not is_exact_symbolic(deduped[-1][1]) and is_exact_symbolic(pe):
                deduped[-1] = (pf, pe)

    deduped[0] = (lo_f, lo_expr)
    deduped[-1] = (hi_f, hi_expr)
    return [p[1] for p in deduped], vertical_crosses


def _sample_midpoint_values(f_eval, g_eval, x0: float, x1: float) -> tuple[float, float, float]:
    for frac in (0.5, 0.37, 0.63, 0.25, 0.75):
        m = x0 + frac * (x1 - x0)
        fm = f_eval(m)
        gm = g_eval(m)
        if math.isfinite(fm) and math.isfinite(gm):
            return m, fm, gm
    raise DomainError(
        f"Functions f(x) and/or g(x) are not real-valued on the interval [{x0:g}, {x1:g}]."
    )


class _QuadSingularityAbort(Exception):
    """Internal abort signal so NaN/Inf never reaches compiled QUADPACK C code."""


def _quad_integrate(integrand: sympy.Expr, x0: float, x1: float) -> tuple[float, float]:
    eval_scalar, _ = make_real_evaluators(integrand)

    def safe_fn(x: float) -> float:
        val = eval_scalar(x)
        if not math.isfinite(val) or abs(val) > 1e150:
            raise _QuadSingularityAbort(f"Non-finite or unbounded integrand value at x = {x:g}")
        return val

    try:
        val, err = sp_integrate.quad(safe_fn, x0, x1, limit=200, epsabs=1e-10, epsrel=1e-10)
    except _QuadSingularityAbort as exc:
        raise DomainError(
            f"Volume integral diverges due to a singularity on [{x0:g}, {x1:g}] ({exc})."
        ) from exc

    if not math.isfinite(val):
        raise DomainError(f"Numerical integration diverged on [{x0:g}, {x1:g}].")
    return float(max(0.0, val)), float(abs(err))


def _integrate_sub_interval(
    integrand: sympy.Expr,
    start: sympy.Expr,
    end: sympy.Expr,
    start_f: float,
    end_f: float,
    allow_symbolic: bool,
    timeout: float,
) -> tuple[sympy.Expr | None, float, float, bool, str | None]:
    if allow_symbolic and is_exact_symbolic(start) and is_exact_symbolic(end):
        status, res = _run_timed_sympy("integrate", (integrand, X_SYMBOL, start, end), timeout=timeout)
        if status == "ok" and res is not None and not res.has(sympy.Integral):
            try:
                simplified = sympy.simplify(res)
                if not simplified.has(sympy.Integral):
                    if simplified.has(sympy.oo, -sympy.oo, sympy.zoo):
                        raise DomainError(
                            f"Volume integral diverges to infinity on [{start_f:g}, {end_f:g}] "
                            "(non-integrable singularity in the region)."
                        )
                    if not simplified.has(sympy.nan):
                        val = expr_to_float(simplified)
                        if val >= -1e-9:
                            return simplified, max(0.0, val), 0.0, False, None
            except DomainError:
                raise
            except Exception:  # noqa: BLE001
                pass
        elif status == "timeout":
            num_val, num_err = _quad_integrate(integrand, start_f, end_f)
            return (
                None,
                num_val,
                num_err,
                True,
                f"Symbolic integration timed out after {timeout:.1f}s on [{start_f:g}, {end_f:g}]; used scipy.integrate.quad.",
            )

        num_val, num_err = _quad_integrate(integrand, start_f, end_f)
        return (
            None,
            num_val,
            num_err,
            True,
            f"Symbolic antiderivative unavailable on [{start_f:g}, {end_f:g}]; used scipy.integrate.quad.",
        )

    num_val, num_err = _quad_integrate(integrand, start_f, end_f)
    return None, num_val, num_err, True, None


def compute_volume(
    f: sympy.Expr,
    g: sympy.Expr,
    bounds: BoundResolution,
    axis_type: Literal["horizontal", "vertical"] = "horizontal",
    axis_val: sympy.Expr = sympy.Integer(0),
    symbolic_timeout: float = 4.0,
) -> VolumeResult:
    """Compute the solid of revolution volume across all selected intervals."""
    warnings: list[str] = list(bounds.warnings)
    f_eval, f_arr = make_real_evaluators(f)
    g_eval, g_arr = make_real_evaluators(g)
    c_f = expr_to_float(axis_val)

    all_splits: list[sympy.Expr] = []
    sub_results: list[SubIntervalResult] = []
    axis_crossing_warned = False
    vertical_overlap_warned = False

    for lo_expr, hi_expr in bounds.selected_intervals:
        lo_f = expr_to_float(lo_expr)
        hi_f = expr_to_float(hi_expr)

        probe_x = np.linspace(lo_f, hi_f, 25)[1:-1]
        if probe_x.size > 0:
            f_vals = f_arr(probe_x)
            g_vals = g_arr(probe_x)
            if not np.any(np.isfinite(f_vals) & np.isfinite(g_vals)):
                raise DomainError(
                    f"f(x) or g(x) is undefined (non-real) over the interval [{lo_f:g}, {hi_f:g}]."
                )

        detected_sings: list[float] = []
        for label, fn_expr in (("f(x)", f), ("g(x)", g)):
            sings = _detect_singularities(fn_expr, lo_expr, hi_expr, timeout=symbolic_timeout)
            if sings:
                detected_sings.extend(sings)
                pts = ", ".join(f"{s:g}" for s in sorted(sings))
                warnings.append(
                    f"Potential discontinuity/singularity detected in {label} on [{lo_f:g}, {hi_f:g}] at x = {pts}."
                )

        splits, vertical_crosses = _collect_interior_splits(
            f, g, lo_expr, hi_expr, axis_type, axis_val, timeout=symbolic_timeout
        )
        all_splits.extend(splits)

        if vertical_crosses and not vertical_overlap_warned:
            warnings.append(
                f"Region crosses the vertical axis of revolution x = {c_f:g}; "
                "the revolved solid overlaps itself. Computing the standard cylindrical shell sum across both sides."
            )
            vertical_overlap_warned = True

        for i in range(len(splits) - 1):
            s0, s1 = splits[i], splits[i + 1]
            s0_f, s1_f = expr_to_float(s0), expr_to_float(s1)
            if s1_f - s0_f <= 1e-12:
                continue

            m, fm, gm = _sample_midpoint_values(f_eval, g_eval, s0_f, s1_f)

            if axis_type == "horizontal":
                rf = fm - c_f
                rg = gm - c_f
                if rf * rg < -1e-12:
                    axis_crossing = True
                    method: Literal["washer", "disk", "envelope", "shell"] = "envelope"
                    if not axis_crossing_warned:
                        warnings.append(
                            f"Axis crossing detected: f(x) and g(x) lie on opposite sides of y = {c_f:g}. "
                            "The revolving region overlaps itself; computing the true swept volume using the outer-radius envelope."
                        )
                        axis_crossing_warned = True
                    integrand = sympy.pi * (f - axis_val) ** 2 if abs(rf) >= abs(rg) else sympy.pi * (g - axis_val) ** 2
                else:
                    axis_crossing = False
                    one_on_axis = (abs(rf) < 1e-11) or (abs(rg) < 1e-11)
                    method = "disk" if one_on_axis else "washer"
                    if abs(rf) >= abs(rg):
                        integrand = sympy.pi * ((f - axis_val) ** 2 - (g - axis_val) ** 2)
                    else:
                        integrand = sympy.pi * ((g - axis_val) ** 2 - (f - axis_val) ** 2)
            else:
                axis_crossing = vertical_crosses
                method = "shell"
                radius_expr = (X_SYMBOL - axis_val) if (m >= c_f) else (axis_val - X_SYMBOL)
                height_expr = (f - g) if (fm >= gm) else (g - f)
                integrand = 2 * sympy.pi * radius_expr * height_expr

            for pole in detected_sings:
                if s0_f - 1e-7 <= pole <= s1_f + 1e-7:
                    if _is_non_integrable_pole(integrand, pole, s0_f, s1_f):
                        raise DomainError(
                            f"Non-integrable singularity detected at x = {pole:g} in [{s0_f:g}, {s1_f:g}]; "
                            "the volume of revolution diverges to infinity."
                        )

            integral_latex = _format_sub_integral_latex(integrand, s0, s1, axis_type)
            allow_symbolic = not bounds.used_numerical_fallback

            exact_sub, num_val, num_err, used_fb, sub_warn = _integrate_sub_interval(
                integrand=integrand,
                start=s0,
                end=s1,
                start_f=s0_f,
                end_f=s1_f,
                allow_symbolic=allow_symbolic,
                timeout=symbolic_timeout,
            )
            if sub_warn:
                warnings.append(sub_warn)

            sub_results.append(
                SubIntervalResult(
                    start=s0,
                    end=s1,
                    start_float=s0_f,
                    end_float=s1_f,
                    integrand_expr=integrand,
                    integral_latex=integral_latex,
                    exact_volume=exact_sub,
                    exact_volume_latex=sympy.latex(exact_sub) if exact_sub is not None else None,
                    numeric_volume=num_val,
                    numeric_error=num_err,
                    method=method,
                    used_numerical_fallback=used_fb,
                    axis_crossing=axis_crossing,
                )
            )

    if not sub_results:
        raise DomainError("No valid sub-intervals with non-zero width were found.")

    total_numeric = float(sum(s.numeric_volume for s in sub_results))
    total_error = float(sum(s.numeric_error for s in sub_results))
    any_fallback = bounds.used_numerical_fallback or any(s.used_numerical_fallback for s in sub_results)

    if not any_fallback and all(s.exact_volume is not None for s in sub_results):
        exact_total = sympy.simplify(sum(s.exact_volume for s in sub_results))  # type: ignore[arg-type]
        exact_total_latex: str | None = sympy.latex(exact_total)
        try:
            total_numeric = expr_to_float(exact_total)
        except ValueError:
            pass
    else:
        exact_total = None
        exact_total_latex = None

    total_integral_latex = " + ".join(s.integral_latex for s in sub_results)
    axis_label = f"y = {sympy.latex(axis_val)}" if axis_type == "horizontal" else f"x = {sympy.latex(axis_val)}"
    unique_warnings = list(dict.fromkeys(warnings))

    return VolumeResult(
        f_expr=f,
        g_expr=g,
        f_latex=sympy.latex(f),
        g_latex=sympy.latex(g),
        axis_type=axis_type,
        axis_val=axis_val,
        axis_label=axis_label,
        bounds=bounds,
        split_points=all_splits,
        sub_intervals=sub_results,
        exact_volume=exact_total,
        exact_volume_latex=exact_total_latex,
        numeric_volume=total_numeric,
        numeric_error=total_error,
        total_integral_latex=total_integral_latex,
        used_numerical_fallback=any_fallback,
        warnings=unique_warnings,
    )


def calculate_solid_volume(
    f_latex: str,
    g_latex: str,
    a_latex: str | None = None,
    b_latex: str | None = None,
    axis: str = "y=0",
    search_range: tuple[float, float] = (-50.0, 50.0),
    interval_index: int | None = None,
    symbolic_timeout: float = 4.0,
) -> VolumeResult:
    """High-level entry point: parse LaTeX inputs, resolve bounds, and compute volume."""
    f_expr, _ = parse_latex_expr(f_latex)
    g_expr, _ = parse_latex_expr(g_latex)

    a_expr = parse_latex_constant(a_latex) if (a_latex is not None and a_latex.strip() != "") else None
    b_expr = parse_latex_constant(b_latex) if (b_latex is not None and b_latex.strip() != "") else None

    axis_type, axis_val = parse_axis(axis)

    bounds = resolve_bounds(
        f=f_expr,
        g=g_expr,
        a=a_expr,
        b=b_expr,
        search_range=search_range,
        interval_index=interval_index,
        timeout=symbolic_timeout,
    )

    return compute_volume(
        f=f_expr,
        g=g_expr,
        bounds=bounds,
        axis_type=axis_type,
        axis_val=axis_val,
        symbolic_timeout=symbolic_timeout,
    )


# =============================================================================
# 2D & 3D Visualizations
# =============================================================================


def _interval_span(result: VolumeResult) -> tuple[float, float]:
    starts = [s.start_float for s in result.sub_intervals]
    ends = [s.end_float for s in result.sub_intervals]
    return min(starts), max(ends)


def create_2d_figure_plotly(result: VolumeResult, n_points: int = 400) -> go.Figure:
    """Create an interactive 2D Plotly chart showing f(x), g(x), shaded region, and axis."""
    _, f_arr = make_real_evaluators(result.f_expr)
    _, g_arr = make_real_evaluators(result.g_expr)
    c_f = expr_to_float(result.axis_val)

    x_min, x_max = _interval_span(result)
    span = max(x_max - x_min, 1e-3)
    pad = 0.2 * span
    x_plot_lo, x_plot_hi = x_min - pad, x_max + pad

    xs_in = np.linspace(x_min, x_max, 240)
    yf_in = f_arr(xs_in)
    yg_in = g_arr(xs_in)
    fin_vals = [c_f] if result.axis_type == "horizontal" else []
    for arr in (yf_in, yg_in):
        mask = np.isfinite(arr)
        if np.any(mask):
            fin_vals.extend([float(np.min(arr[mask])), float(np.max(arr[mask]))])
    y_data_min = min(fin_vals) if fin_vals else -1.0
    y_data_max = max(fin_vals) if fin_vals else 1.0
    y_span = max(y_data_max - y_data_min, 0.8)
    y_pad = 0.18 * y_span
    y_lo, y_hi = y_data_min - y_pad, y_data_max + y_pad

    xs_full = np.linspace(x_plot_lo, x_plot_hi, n_points)
    yf_full = f_arr(xs_full)
    yg_full = g_arr(xs_full)
    yf_full = np.where((yf_full >= y_lo - 2.0 * y_span) & (yf_full <= y_hi + 2.0 * y_span), yf_full, np.nan)
    yg_full = np.where((yg_full >= y_lo - 2.0 * y_span) & (yg_full <= y_hi + 2.0 * y_span), yg_full, np.nan)

    fig = go.Figure()

    for idx, sub in enumerate(result.sub_intervals):
        xs_reg = np.linspace(sub.start_float, sub.end_float, 140)
        yf_reg = f_arr(xs_reg)
        yg_reg = g_arr(xs_reg)
        valid = np.isfinite(yf_reg) & np.isfinite(yg_reg)
        if np.any(valid):
            xv = xs_reg[valid]
            yfv = yf_reg[valid]
            ygv = yg_reg[valid]
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([xv, xv[::-1]]),
                    y=np.concatenate([yfv, ygv[::-1]]),
                    fill="toself",
                    fillcolor="rgba(15, 118, 110, 0.18)",
                    line=dict(color="rgba(15, 118, 110, 0.0)"),
                    name="Enclosed Region" if idx == 0 else None,
                    showlegend=(idx == 0),
                    hoverinfo="skip",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=xs_full,
            y=yf_full,
            mode="lines",
            name="f(x)",
            line=dict(color="#0F766E", width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs_full,
            y=yg_full,
            mode="lines",
            name="g(x)",
            line=dict(color="#C2410C", width=2.8),
        )
    )

    if result.axis_type == "horizontal":
        fig.add_trace(
            go.Scatter(
                x=[x_plot_lo, x_plot_hi],
                y=[c_f, c_f],
                mode="lines",
                name=f"Axis (y = {c_f:g})",
                line=dict(color="#B91C1C", width=2, dash="dash"),
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[c_f, c_f],
                y=[y_lo, y_hi],
                mode="lines",
                name=f"Axis (x = {c_f:g})",
                line=dict(color="#B91C1C", width=2, dash="dash"),
            )
        )

    f_scalar, _ = make_real_evaluators(result.f_expr)
    pts_x: list[float] = []
    pts_y: list[float] = []
    for root in result.bounds.all_roots:
        rx = expr_to_float(root)
        ry = f_scalar(rx)
        if np.isfinite(ry):
            pts_x.append(rx)
            pts_y.append(ry)
    if pts_x:
        fig.add_trace(
            go.Scatter(
                x=pts_x,
                y=pts_y,
                mode="markers",
                name="Intersections",
                marker=dict(color="#0F172A", size=8, symbol="circle", line=dict(color="#FFFFFF", width=1.5)),
            )
        )

    fig.update_layout(
        title=dict(text="2D Cross-Section & Enclosed Region", x=0.0, xanchor="left"),
        xaxis_title="x",
        yaxis_title="y",
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        xaxis=dict(range=[x_plot_lo, x_plot_hi], gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        yaxis=dict(range=[y_lo, y_hi], gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        hovermode="x unified",
        height=500,
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=48, r=24, t=52, b=92),
    )
    return fig


def create_3d_figure_plotly(
    result: VolumeResult,
    n_x: int = 75,
    n_theta: int = 60,
    theta_max: float = 1.5 * np.pi,
    opacity: float = 1.0,
) -> go.Figure:
    """Create an interactive 3D Plotly surface mesh of the solid of revolution."""
    _, f_arr = make_real_evaluators(result.f_expr)
    _, g_arr = make_real_evaluators(result.g_expr)
    f_scalar, _ = make_real_evaluators(result.f_expr)
    g_scalar, _ = make_real_evaluators(result.g_expr)

    c_f = expr_to_float(result.axis_val)
    is_cutaway = float(theta_max) < (2.0 * np.pi - 1e-4)
    if is_cutaway:
        theta_start = 2.0 * np.pi - float(theta_max)
        theta_end = 2.0 * np.pi
    else:
        theta_start = 0.0
        theta_end = 2.0 * np.pi
    theta = np.linspace(theta_start, theta_end, n_theta)

    surface_lighting = dict(ambient=0.68, diffuse=0.82, specular=0.22, roughness=0.55, fresnel=0.15)
    x_contours = dict(x=dict(show=True, color="rgba(15, 23, 42, 0.16)", width=1))
    f_colorscale = [[0.0, "#2DD4BF"], [0.5, "#0F766E"], [1.0, "#115E59"]]
    g_colorscale = [[0.0, "#FDBA74"], [0.5, "#EA580C"], [1.0, "#9A3412"]]
    wall_colorscale = [[0.0, "#5EEAD4"], [1.0, "#14B8A6"]]
    cap_colorscale = [[0.0, "#CBD5E1"], [1.0, "#64748B"]]
    fig = go.Figure()

    max_abs_radius = 0.0
    max_abs_dx = 0.0

    for idx, (lo_expr, hi_expr) in enumerate(result.bounds.selected_intervals):
        lo_f, hi_f = expr_to_float(lo_expr), expr_to_float(hi_expr)
        xs = np.linspace(lo_f, hi_f, n_x)
        yf = f_arr(xs)
        yg = g_arr(xs)

        X_grid, T_grid = np.meshgrid(xs, theta)

        if result.axis_type == "horizontal":
            rf_1d = yf - c_f
            rg_1d = yg - c_f
            max_rad_f = float(np.nanmax(np.abs(rf_1d))) if np.any(np.isfinite(rf_1d)) else 0.0
            max_rad_g = float(np.nanmax(np.abs(rg_1d))) if np.any(np.isfinite(rg_1d)) else 0.0
            max_abs_radius = max(max_abs_radius, max_rad_f, max_rad_g)

            if max_rad_f > 1e-6:
                Rf = np.broadcast_to(rf_1d, X_grid.shape)
                fig.add_trace(
                    go.Surface(
                        x=X_grid,
                        y=c_f + Rf * np.cos(T_grid),
                        z=Rf * np.sin(T_grid),
                        colorscale=f_colorscale,
                        showscale=False,
                        opacity=opacity,
                        lighting=surface_lighting,
                        contours=x_contours,
                        name="f(x) surface" if idx == 0 else None,
                        hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra>f(x)</extra>",
                    )
                )

            if max_rad_g > 1e-6:
                Rg = np.broadcast_to(rg_1d, X_grid.shape)
                fig.add_trace(
                    go.Surface(
                        x=X_grid,
                        y=c_f + Rg * np.cos(T_grid),
                        z=Rg * np.sin(T_grid),
                        colorscale=g_colorscale,
                        showscale=False,
                        opacity=opacity,
                        lighting=surface_lighting,
                        contours=x_contours,
                        name="g(x) surface" if idx == 0 else None,
                        hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra>g(x)</extra>",
                    )
                )

            if is_cutaway:
                u = np.linspace(0.0, 1.0, 18)
                X_wall = np.broadcast_to(xs, (len(u), len(xs)))
                R_wall = (1.0 - u[:, None]) * rg_1d[None, :] + u[:, None] * rf_1d[None, :]
                for t_cut in (theta_start, theta_end):
                    fig.add_trace(
                        go.Surface(
                            x=X_wall,
                            y=c_f + R_wall * np.cos(t_cut),
                            z=R_wall * np.sin(t_cut),
                            colorscale=wall_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )
                    for r_curve in (rf_1d, rg_1d):
                        fig.add_trace(
                            go.Scatter3d(
                                x=xs,
                                y=c_f + r_curve * np.cos(t_cut),
                                z=r_curve * np.sin(t_cut),
                                mode="lines",
                                line=dict(color="#0F172A", width=3),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )

            for end_x in (lo_f, hi_f):
                r1 = f_scalar(end_x) - c_f
                r2 = g_scalar(end_x) - c_f
                if np.isfinite(r1) and np.isfinite(r2) and abs(r1 - r2) > 1e-6:
                    r_vals = np.linspace(r1, r2, 16)
                    R_cap, T_cap = np.meshgrid(r_vals, theta)
                    fig.add_trace(
                        go.Surface(
                            x=np.full_like(R_cap, end_x),
                            y=c_f + R_cap * np.cos(T_cap),
                            z=R_cap * np.sin(T_cap),
                            colorscale=cap_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )
        else:
            R_grid = X_grid - c_f
            max_abs_dx = max(max_abs_dx, float(np.max(np.abs(xs - c_f))))
            Zf = np.broadcast_to(yf, X_grid.shape)
            Zg = np.broadcast_to(yg, X_grid.shape)

            fig.add_trace(
                go.Surface(
                    x=c_f + R_grid * np.cos(T_grid),
                    y=R_grid * np.sin(T_grid),
                    z=Zf,
                    colorscale=f_colorscale,
                    showscale=False,
                    opacity=opacity,
                    lighting=surface_lighting,
                    contours=x_contours,
                    name="f(x) surface" if idx == 0 else None,
                    hovertemplate="x=%{x:.3f}<br>depth=%{y:.3f}<br>y=%{z:.3f}<extra>f(x)</extra>",
                )
            )
            fig.add_trace(
                go.Surface(
                    x=c_f + R_grid * np.cos(T_grid),
                    y=R_grid * np.sin(T_grid),
                    z=Zg,
                    colorscale=g_colorscale,
                    showscale=False,
                    opacity=opacity,
                    lighting=surface_lighting,
                    contours=x_contours,
                    name="g(x) surface" if idx == 0 else None,
                    hovertemplate="x=%{x:.3f}<br>depth=%{y:.3f}<br>y=%{z:.3f}<extra>g(x)</extra>",
                )
            )

            if is_cutaway:
                u = np.linspace(0.0, 1.0, 18)
                r_1d = xs - c_f
                Z_wall = (1.0 - u[:, None]) * yg[None, :] + u[:, None] * yf[None, :]
                R_wall = np.broadcast_to(r_1d, Z_wall.shape)
                for t_cut in (theta_start, theta_end):
                    fig.add_trace(
                        go.Surface(
                            x=c_f + R_wall * np.cos(t_cut),
                            y=R_wall * np.sin(t_cut),
                            z=Z_wall,
                            colorscale=wall_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )
                    for z_curve in (yf, yg):
                        fig.add_trace(
                            go.Scatter3d(
                                x=c_f + r_1d * np.cos(t_cut),
                                y=r_1d * np.sin(t_cut),
                                z=z_curve,
                                mode="lines",
                                line=dict(color="#0F172A", width=3),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )

            for end_x in (lo_f, hi_f):
                y1, y2 = f_scalar(end_x), g_scalar(end_x)
                r_end = end_x - c_f
                if np.isfinite(y1) and np.isfinite(y2) and abs(y1 - y2) > 1e-6 and abs(r_end) > 1e-6:
                    z_vals = np.linspace(y1, y2, 16)
                    Z_cap, T_cap = np.meshgrid(z_vals, theta)
                    fig.add_trace(
                        go.Surface(
                            x=c_f + r_end * np.cos(T_cap),
                            y=r_end * np.sin(T_cap),
                            z=Z_cap,
                            colorscale=cap_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )

    x_min, x_max = _interval_span(result)
    span = max(x_max - x_min, 1e-3)
    default_camera = dict(eye=dict(x=1.55, y=1.65, z=1.2))
    axis_style = dict(backgroundcolor="#F8FAFC", gridcolor="#E2E8F0", showbackground=True)
    if result.axis_type == "horizontal":
        fig.add_trace(
            go.Scatter3d(
                x=[x_min - 0.15 * span, x_max + 0.15 * span],
                y=[c_f, c_f],
                z=[0.0, 0.0],
                mode="lines",
                line=dict(color="#B91C1C", width=5, dash="dash"),
                name=f"Axis y = {c_f:g}",
            )
        )
        d_rad = max(2.0 * max_abs_radius, 1e-3)
        rx = float(np.clip(span / d_rad, 0.55, 1.85))
        scene_cfg = dict(
            xaxis=dict(title="x", **axis_style),
            yaxis=dict(title="y", **axis_style),
            zaxis=dict(title="z", **axis_style),
            aspectmode="manual",
            aspectratio=dict(x=rx, y=1.0, z=1.0),
            camera=default_camera,
        )
    else:
        xs_sample = np.linspace(x_min, x_max, 50)
        ys_all = np.concatenate([f_arr(xs_sample), g_arr(xs_sample)])
        ys_fin = ys_all[np.isfinite(ys_all)]
        y_lo = float(np.min(ys_fin)) if ys_fin.size else -1.0
        y_hi = float(np.max(ys_fin)) if ys_fin.size else 1.0
        y_span = max(y_hi - y_lo, 1e-3)
        fig.add_trace(
            go.Scatter3d(
                x=[c_f, c_f],
                y=[0.0, 0.0],
                z=[y_lo - 0.15 * y_span, y_hi + 0.15 * y_span],
                mode="lines",
                line=dict(color="#B91C1C", width=5, dash="dash"),
                name=f"Axis x = {c_f:g}",
            )
        )
        dr = max(2.0 * max_abs_dx, 1e-3)
        rz = float(np.clip(y_span / dr, 0.55, 1.85))
        scene_cfg = dict(
            xaxis=dict(title="x", **axis_style),
            yaxis=dict(title="depth", **axis_style),
            zaxis=dict(title="y", **axis_style),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=rz),
            camera=default_camera,
        )

    fig.update_layout(
        title="3D Solid of Revolution",
        scene=scene_cfg,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        height=500,
        margin=dict(l=0, r=0, t=48, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=-0.02, xanchor="center", x=0.5),
    )
    return fig


def export_matplotlib_plots(result: VolumeResult, output_path: str | Path) -> Path:
    """Export a side-by-side 2D cross-section and 3D revolution image via Matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, f_arr = make_real_evaluators(result.f_expr)
    _, g_arr = make_real_evaluators(result.g_expr)
    c_f = expr_to_float(result.axis_val)
    x_min, x_max = _interval_span(result)
    span = max(x_max - x_min, 1e-3)
    pad = 0.2 * span

    fig = plt.figure(figsize=(12, 5), dpi=150)

    ax2d = fig.add_subplot(1, 2, 1)
    xs_full = np.linspace(x_min - pad, x_max + pad, 300)
    ax2d.plot(xs_full, f_arr(xs_full), color="#0F766E", lw=2, label="f(x)")
    ax2d.plot(xs_full, g_arr(xs_full), color="#C2410C", lw=2, label="g(x)")
    for lo_expr, hi_expr in result.bounds.selected_intervals:
        xs_reg = np.linspace(expr_to_float(lo_expr), expr_to_float(hi_expr), 200)
        ax2d.fill_between(xs_reg, f_arr(xs_reg), g_arr(xs_reg), color="#0F766E", alpha=0.2)
    if result.axis_type == "horizontal":
        ax2d.axhline(c_f, color="#B91C1C", ls="--", lw=1.5, label=f"y = {c_f:g}")
    else:
        ax2d.axvline(c_f, color="#B91C1C", ls="--", lw=1.5, label=f"x = {c_f:g}")
    ax2d.set_title("2D Cross-Section")
    ax2d.set_xlabel("x")
    ax2d.set_ylabel("y")
    ax2d.grid(True, alpha=0.3)
    ax2d.legend()

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    theta = np.linspace(0.0, 2.0 * np.pi, 48)
    for lo_expr, hi_expr in result.bounds.selected_intervals:
        xs = np.linspace(expr_to_float(lo_expr), expr_to_float(hi_expr), 50)
        X_grid, T_grid = np.meshgrid(xs, theta)
        yf, yg = f_arr(xs), g_arr(xs)
        if result.axis_type == "horizontal":
            Rf = np.broadcast_to(yf - c_f, X_grid.shape)
            Rg = np.broadcast_to(yg - c_f, X_grid.shape)
            ax3d.plot_surface(X_grid, c_f + Rf * np.cos(T_grid), Rf * np.sin(T_grid), color="#0F766E", alpha=0.65)
            ax3d.plot_surface(X_grid, c_f + Rg * np.cos(T_grid), Rg * np.sin(T_grid), color="#EA580C", alpha=0.55)
            ax3d.set_xlabel("x")
            ax3d.set_ylabel("y")
            ax3d.set_zlabel("z")
        else:
            R_grid = X_grid - c_f
            Zf = np.broadcast_to(yf, X_grid.shape)
            Zg = np.broadcast_to(yg, X_grid.shape)
            ax3d.plot_surface(c_f + R_grid * np.cos(T_grid), R_grid * np.sin(T_grid), Zf, color="#0F766E", alpha=0.65)
            ax3d.plot_surface(c_f + R_grid * np.cos(T_grid), R_grid * np.sin(T_grid), Zg, color="#EA580C", alpha=0.55)
            ax3d.set_xlabel("x")
            ax3d.set_ylabel("depth")
            ax3d.set_zlabel("y")
    ax3d.set_title(f"3D Solid (V ≈ {result.numeric_volume:.6f})")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# CLI Interface (Flag Mode + Interactive Prompt Loop + --gui Launcher)
# =============================================================================


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


def _parse_search_range(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("Search range must be formatted as 'min,max' (e.g., '-50,50').")
    lo, hi = float(parts[0]), float(parts[1])
    if lo >= hi:
        raise ValueError("Search range minimum must be strictly less than maximum.")
    return lo, hi


def _fmt_bound(expr: sympy.Expr) -> str:
    if is_exact_symbolic(expr):
        return f"{expr} ({expr_to_float(expr):.6g})"
    return f"{expr_to_float(expr):.8g}"


def _result_to_dict(result: VolumeResult) -> dict[str, Any]:
    return {
        "f_latex": result.f_latex,
        "g_latex": result.g_latex,
        "axis_type": result.axis_type,
        "axis_label": result.axis_label,
        "bound_mode": result.bounds.mode,
        "intervals": [
            [expr_to_float(lo), expr_to_float(hi)]
            for lo, hi in result.bounds.selected_intervals
        ],
        "split_points": [expr_to_float(p) for p in result.split_points],
        "integral_latex": result.total_integral_latex,
        "exact_volume_latex": result.exact_volume_latex,
        "exact_volume_str": str(result.exact_volume) if result.exact_volume is not None else None,
        "numeric_volume": result.numeric_volume,
        "numeric_error": result.numeric_error,
        "used_numerical_fallback": result.used_numerical_fallback,
        "warnings": result.warnings,
    }


def _print_result(result: VolumeResult) -> None:
    print("\n" + "=" * 68)
    print("  Solid of Revolution Volume Result")
    print("=" * 68)
    print(f"  f(x)            : {result.f_latex}")
    print(f"  g(x)            : {result.g_latex}")
    print(f"  Axis            : {result.axis_label} ({result.axis_type})")
    print(f"  Bound Mode      : {result.bounds.mode}")

    interval_strs = [
        f"[{_fmt_bound(lo)}, {_fmt_bound(hi)}]"
        for lo, hi in result.bounds.selected_intervals
    ]
    print(f"  Interval(s)     : {', '.join(interval_strs)}")

    methods = ", ".join(dict.fromkeys(s.method for s in result.sub_intervals))
    print(f"  Method(s)       : {methods}")
    print(f"  Integral (LaTeX): V = {result.total_integral_latex}")

    if result.exact_volume is not None:
        print(f"  Exact Volume    : {result.exact_volume}   (LaTeX: {result.exact_volume_latex})")
    else:
        print("  Exact Volume    : N/A (computed numerically)")

    if result.used_numerical_fallback:
        print(f"  Numeric Volume  : {result.numeric_volume:.10f}  (± {result.numeric_error:.2e})")
    else:
        print(f"  Numeric Volume  : {result.numeric_volume:.10f}")

    if result.warnings:
        print("\n  Warnings:")
        for w in result.warnings:
            print(f"    [!] {w}")
    print("=" * 68 + "\n")


def _run_interactive_cli(search_range: tuple[float, float], timeout: float) -> int:
    print("Solid of Revolution Volume Calculator (Interactive Mode)")
    print("Enter pure LaTeX expressions (e.g., x^2, \\sqrt{x}, \\sin(x)). Press Ctrl+C or type 'q' to exit.\n")

    while True:
        try:
            raw_f = input("f(x) (LaTeX): ").strip()
            if raw_f.lower() in ("q", "quit", "exit"):
                return 0
            raw_g = input("g(x) (LaTeX): ").strip()
            if raw_g.lower() in ("q", "quit", "exit"):
                return 0
            raw_a = input("Lower bound a (press Enter to auto-detect): ").strip()
            raw_b = input("Upper bound b (press Enter to auto-detect): ").strip()
            raw_axis = input("Axis of revolution [default y=0]: ").strip() or "y=0"
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        try:
            f_expr, _ = parse_latex_expr(raw_f)
            g_expr, _ = parse_latex_expr(raw_g)
            a_expr = parse_latex_constant(raw_a) if raw_a else None
            b_expr = parse_latex_constant(raw_b) if raw_b else None
            axis_type, axis_val = parse_axis(raw_axis)

            bounds = resolve_bounds(
                f_expr,
                g_expr,
                a=a_expr,
                b=b_expr,
                search_range=search_range,
                timeout=timeout,
            )

            if bounds.mode == "auto" and len(bounds.intervals) > 1:
                print(f"\nDetected {len(bounds.all_roots)} real intersections ({len(bounds.intervals)} enclosed regions):")
                for idx, (lo, hi) in enumerate(bounds.intervals, start=1):
                    print(f"  {idx}. [{_fmt_bound(lo)}, {_fmt_bound(hi)}]")
                choice = input("Select region number (press Enter to sum ALL): ").strip()
                if choice:
                    chosen_idx = int(choice) - 1
                    bounds = resolve_bounds(
                        f_expr,
                        g_expr,
                        a=None,
                        b=None,
                        search_range=search_range,
                        interval_index=chosen_idx,
                        timeout=timeout,
                    )

            result = compute_volume(
                f_expr,
                g_expr,
                bounds,
                axis_type=axis_type,
                axis_val=axis_val,
                symbolic_timeout=timeout,
            )
            _print_result(result)
        except (CalculatorError, ValueError) as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)

        try:
            again = input("Calculate another? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if again not in ("y", "yes"):
            return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="All-in-One Solid of Revolution Volume Calculator (LaTeX -> Symbolic/Numeric Volume + 2D/3D Plots + GUI)."
    )
    parser.add_argument("--gui", action="store_true", help="Launch the interactive Streamlit Web GUI")
    parser.add_argument("--port", type=int, default=8501, help="Port for --gui Streamlit server (default: 8501)")
    parser.add_argument("--f", dest="f_latex", help="LaTeX expression for f(x) (e.g. 'x^2')")
    parser.add_argument("--g", dest="g_latex", help="LaTeX expression for g(x) (e.g. '\\sqrt{x}')")
    parser.add_argument("--a", dest="a_latex", default=None, help="Optional lower bound in LaTeX (e.g. '0')")
    parser.add_argument("--b", dest="b_latex", default=None, help="Optional upper bound in LaTeX (e.g. '\\pi')")
    parser.add_argument(
        "--axis",
        default="y=0",
        help="Axis of revolution: 'y=c', 'x=c', 'x-axis', or 'y-axis' (default: 'y=0')",
    )
    parser.add_argument(
        "--search-range",
        default="-50,50",
        help="Numerical root-finding window 'min,max' when auto-detecting bounds (default: '-50,50')",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Optional 0-based sub-interval index to evaluate when >= 3 intersections exist",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=4.0,
        help="Symbolic integration/root-finding timeout in seconds (default: 4.0)",
    )
    parser.add_argument(
        "--save-plot",
        default=None,
        help="Optional file path to export a 2D/3D Matplotlib PNG summary plot",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON instead of formatted terminal text",
    )
    return parser


def cli_main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.gui:
        script_path = str(Path(__file__).resolve())
        proc = subprocess.run(
            [sys.executable, "-m", "streamlit", "run", script_path, "--server.port", str(args.port)],
            check=False,
        )
        return int(proc.returncode)

    try:
        search_range = _parse_search_range(args.search_range)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.f_latex is None and args.g_latex is None:
        return _run_interactive_cli(search_range=search_range, timeout=args.timeout)

    if args.f_latex is None or args.g_latex is None:
        print("Error: Both --f and --g must be provided in flag mode.", file=sys.stderr)
        return 2

    try:
        result = calculate_solid_volume(
            f_latex=args.f_latex,
            g_latex=args.g_latex,
            a_latex=args.a_latex,
            b_latex=args.b_latex,
            axis=args.axis,
            search_range=search_range,
            interval_index=args.interval,
            symbolic_timeout=args.timeout,
        )
    except CalculatorError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.save_plot:
        out_path = export_matplotlib_plots(result, args.save_plot)
        if not args.json:
            print(f"Saved plot to: {out_path}")

    if args.json:
        print(json.dumps(_result_to_dict(result), indent=2))
    else:
        _print_result(result)
    return 0


# =============================================================================
# Streamlit Web GUI
# =============================================================================

_GUI_PRESETS: dict[str, dict[str, str]] = {
    "Polynomial Enclosed Area": {
        "f": "x",
        "g": "x^2",
        "bound_mode": "Auto-detect bounds from intersections",
        "a": "0",
        "b": "1",
    },
    "Trigonometric Arch": {
        "f": r"\sin(x)",
        "g": "0",
        "bound_mode": "Specify manual bounds [a, b]",
        "a": "0",
        "b": r"\pi",
    },
    "Multiple Intersections": {
        "f": "x^3",
        "g": "x",
        "bound_mode": "Auto-detect bounds from intersections",
        "a": "-1",
        "b": "1",
    },
    "Transcendental Intersection": {
        "f": "e^x",
        "g": "2x + 2",
        "bound_mode": "Auto-detect bounds from intersections",
        "a": "-1",
        "b": "2",
    },
    "Axis-Crossing Region": {
        "f": "x",
        "g": "-1",
        "bound_mode": "Specify manual bounds [a, b]",
        "a": "0",
        "b": "2",
    },
    "Logarithmic Curve": {
        "f": r"\ln(x)",
        "g": "0",
        "bound_mode": "Specify manual bounds [a, b]",
        "a": "1",
        "b": "e",
    },
}

_CUSTOM_CSS = """
<style>
:root {
    --bg-page: #F7F8FA;
    --bg-sidebar: #EEF2F6;
    --bg-card: #FFFFFF;
    --border-subtle: #DCE3EC;
    --text-primary: #0F172A;
    --text-muted: #475569;
    --accent-teal: #0F766E;
    --accent-teal-hover: #115E59;
    --accent-teal-soft: #E6F4F1;
    --accent-terracotta: #C2410C;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
}

[data-testid="stSidebar"] .stButton > button,
.stButton > button {
    min-height: 3.1rem;
    padding: 0.7rem 1rem;
    font-size: 0.98rem;
    font-weight: 600;
    border-radius: 8px;
    background-color: var(--bg-card);
    border: 1px solid #CBD5E1;
    color: var(--text-primary);
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

[data-testid="stSidebar"] .stButton > button:hover,
.stButton > button:hover {
    background-color: var(--accent-teal-soft);
    border-color: var(--accent-teal);
    color: var(--accent-teal-hover);
}

[data-testid="stSidebar"] .stButton > button:focus-visible,
.stButton > button:focus-visible {
    outline: 2px solid var(--accent-teal);
    outline-offset: 2px;
}

[data-testid="stSidebar"] input[type="text"] {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.98rem;
}

.section-kicker {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.desmos-row-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
}

.desmos-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.35rem;
    height: 1.35rem;
    border-radius: 50%;
    font-size: 0.75rem;
    font-weight: 700;
    color: #FFFFFF;
}

.badge-f { background-color: var(--accent-teal); }
.badge-g { background-color: var(--accent-terracotta); }
.badge-bounds { background-color: #475569; }

.desmos-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-primary);
}

[data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
}
</style>
"""


def _format_interval_label(lo: sympy.Expr, hi: sympy.Expr) -> str:
    lo_s = f"{lo}" if is_exact_symbolic(lo) else f"{expr_to_float(lo):.5g}"
    hi_s = f"{hi}" if is_exact_symbolic(hi) else f"{expr_to_float(hi):.5g}"
    return f"[{lo_s}, {hi_s}]"


def run_gui() -> None:
    """Render the Streamlit Web GUI."""
    import streamlit as st

    def _init_session_state() -> None:
        defaults = _GUI_PRESETS["Polynomial Enclosed Area"]
        for key, val in (
            ("f_input", defaults["f"]),
            ("g_input", defaults["g"]),
            ("bound_mode", defaults["bound_mode"]),
            ("a_input", defaults["a"]),
            ("b_input", defaults["b"]),
        ):
            if key not in st.session_state:
                st.session_state[key] = val

    def _apply_preset(preset_name: str) -> None:
        preset = _GUI_PRESETS[preset_name]
        st.session_state["f_input"] = preset["f"]
        st.session_state["g_input"] = preset["g"]
        st.session_state["bound_mode"] = preset["bound_mode"]
        st.session_state["a_input"] = preset["a"]
        st.session_state["b_input"] = preset["b"]

    st.set_page_config(
        page_title="Solid of Revolution Volume Calculator",
        page_icon="∫",
        layout="wide",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    st.title("Solid of Revolution Volume Calculator")
    st.caption("Enter LaTeX expressions for f(x) and g(x) — revolved around the x-axis (y = 0)")

    with st.sidebar:
        st.markdown('<div class="section-kicker">Expression List</div>', unsafe_allow_html=True)

        f_expr = None
        with st.container(border=True):
            st.markdown(
                '<div class="desmos-row-header">'
                '<span class="desmos-badge badge-f">1</span>'
                '<span class="desmos-title">f(x) =</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            f_raw = st.text_input(
                "f(x)",
                key="f_input",
                label_visibility="collapsed",
                placeholder=r"e.g. \sin(x) or x^2",
            )
            try:
                f_expr, _ = parse_latex_expr(f_raw)
                st.latex(rf"f(x) = {sympy.latex(f_expr)}")
            except CalculatorError as exc:
                st.error(str(exc))

        g_expr = None
        with st.container(border=True):
            st.markdown(
                '<div class="desmos-row-header">'
                '<span class="desmos-badge badge-g">2</span>'
                '<span class="desmos-title">g(x) =</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            g_raw = st.text_input(
                "g(x)",
                key="g_input",
                label_visibility="collapsed",
                placeholder=r"e.g. 0 or \sqrt{x}",
            )
            try:
                g_expr, _ = parse_latex_expr(g_raw)
                st.latex(rf"g(x) = {sympy.latex(g_expr)}")
            except CalculatorError as exc:
                st.error(str(exc))

        a_expr = None
        b_expr = None
        search_min, search_max = -50.0, 50.0
        with st.container(border=True):
            st.markdown(
                '<div class="desmos-row-header">'
                '<span class="desmos-badge badge-bounds">3</span>'
                '<span class="desmos-title">Domain / Bounds</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            bound_mode = st.radio(
                "Bound Resolution",
                options=[
                    "Auto-detect bounds from intersections",
                    "Specify manual bounds [a, b]",
                ],
                key="bound_mode",
                label_visibility="collapsed",
            )
            if bound_mode == "Specify manual bounds [a, b]":
                col_a, col_b = st.columns(2)
                with col_a:
                    a_raw = st.text_input("Lower a", key="a_input", placeholder="0")
                with col_b:
                    b_raw = st.text_input("Upper b", key="b_input", placeholder=r"\pi")
                try:
                    a_expr = parse_latex_constant(a_raw)
                    b_expr = parse_latex_constant(b_raw)
                    st.latex(rf"{sympy.latex(a_expr)} \le x \le {sympy.latex(b_expr)}")
                except CalculatorError as exc:
                    st.error(str(exc))
            else:
                with st.expander("Search Window", expanded=False):
                    c1, c2 = st.columns(2)
                    with c1:
                        search_min = st.number_input("Min", value=-50.0, step=10.0)
                    with c2:
                        search_max = st.number_input("Max", value=50.0, step=10.0)

        st.divider()
        st.markdown('<div class="section-kicker">Preset Examples</div>', unsafe_allow_html=True)
        for idx, name in enumerate(_GUI_PRESETS):
            st.button(
                name,
                key=f"preset_{idx}",
                on_click=_apply_preset,
                args=(name,),
                width="stretch",
            )

    if f_expr is None or g_expr is None:
        st.info("Fix the input error(s) in the sidebar to compute the volume.")
        return
    if bound_mode == "Specify manual bounds [a, b]" and (a_expr is None or b_expr is None):
        st.info("Enter valid constant bounds for a and b.")
        return

    try:
        bounds = resolve_bounds(
            f=f_expr,
            g=g_expr,
            a=a_expr if bound_mode == "Specify manual bounds [a, b]" else None,
            b=b_expr if bound_mode == "Specify manual bounds [a, b]" else None,
            search_range=(float(search_min), float(search_max)),
        )
    except CalculatorError as exc:
        st.error(str(exc))
        return

    if bounds.mode == "auto" and len(bounds.intervals) > 1:
        options = ["All enclosed regions (sum)"] + [
            f"Region {i + 1}: {_format_interval_label(lo, hi)}"
            for i, (lo, hi) in enumerate(bounds.intervals)
        ]
        selected_label = st.selectbox(
            f"Detected {len(bounds.all_roots)} intersections forming {len(bounds.intervals)} enclosed regions:",
            options=options,
            index=0,
        )
        if selected_label != options[0]:
            chosen_idx = options.index(selected_label) - 1
            bounds = resolve_bounds(
                f=f_expr,
                g=g_expr,
                a=None,
                b=None,
                search_range=(float(search_min), float(search_max)),
                interval_index=chosen_idx,
            )

    try:
        result = compute_volume(
            f=f_expr,
            g=g_expr,
            bounds=bounds,
            axis_type="horizontal",
            axis_val=sympy.Integer(0),
        )
    except CalculatorError as exc:
        st.error(str(exc))
        return

    for warning in result.warnings:
        st.warning(warning)

    m1, m2, m3 = st.columns([1.2, 1.1, 1.0], gap="medium")
    with m1:
        with st.container(border=True, height=155):
            st.markdown('<div class="section-kicker">Exact Symbolic Volume</div>', unsafe_allow_html=True)
            if result.exact_volume_latex is not None:
                st.latex(rf"V = {result.exact_volume_latex}")
            else:
                st.caption("Computed numerically (quadrature fallback)")
    with m2:
        with st.container(border=True, height=155):
            st.markdown('<div class="section-kicker">Decimal Volume</div>', unsafe_allow_html=True)
            st.metric(
                label="Decimal Volume",
                value=f"{result.numeric_volume:.8f}",
                label_visibility="collapsed",
            )
            sub_txt = (
                f"Quadrature ± {result.numeric_error:.2e}"
                if result.used_numerical_fallback
                else "Exact evaluation"
            )
            st.caption(sub_txt)
    with m3:
        with st.container(border=True, height=155):
            st.markdown('<div class="section-kicker">Method & Region</div>', unsafe_allow_html=True)
            methods = ", ".join(dict.fromkeys(s.method.capitalize() for s in result.sub_intervals))
            intervals_txt = ", ".join(
                _format_interval_label(lo, hi) for lo, hi in result.bounds.selected_intervals
            )
            st.metric(
                label="Method",
                value=methods,
                label_visibility="collapsed",
            )
            st.caption(f"Interval(s): {intervals_txt}")

    col_2d, col_3d = st.columns([1.0, 1.3], gap="medium")
    with col_2d:
        with st.container(border=True):
            fig_2d = create_2d_figure_plotly(result)
            st.plotly_chart(fig_2d, width="stretch")
    with col_3d:
        with st.container(border=True):
            fig_3d = create_3d_figure_plotly(
                result,
                theta_max=math.radians(270),
                opacity=1.0,
            )
            st.plotly_chart(fig_3d, width="stretch")

    with st.container(border=True):
        st.markdown('<div class="section-kicker">Integral Setup</div>', unsafe_allow_html=True)
        st.latex(rf"V = {result.total_integral_latex}")

        with st.expander(f"Sub-interval Breakdown ({len(result.sub_intervals)} piece(s))", expanded=False):
            for idx, sub in enumerate(result.sub_intervals, start=1):
                label = f"**Piece {idx}** — `[{sub.start_float:.6g}, {sub.end_float:.6g}]` · Method: **{sub.method}**"
                if sub.axis_crossing:
                    label += " · *(axis-crossing outer envelope)*"
                st.markdown(label)
                if sub.exact_volume_latex is not None:
                    st.latex(
                        rf"V_{idx} = {sub.integral_latex} = {sub.exact_volume_latex} \approx {sub.numeric_volume:.8f}"
                    )
                else:
                    st.latex(
                        rf"V_{idx} = {sub.integral_latex} \approx {sub.numeric_volume:.8f} \pm {sub.numeric_error:.2e}"
                    )


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:  # noqa: BLE001
        return False


if _running_in_streamlit():
    run_gui()
elif __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--_worker":
        _run_worker_stdio()
    else:
        raise SystemExit(cli_main())
