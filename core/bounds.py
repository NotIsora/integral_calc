"""Symbolic and numerical intersection solving and bound resolution."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
import sympy
from scipy import optimize

from core._worker import run_timed_sympy
from core.exceptions import BoundResolutionError, InsufficientIntersectionsError
from core.parser import X_SYMBOL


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
    """Build scalar and vectorized real-valued evaluators for ``expr(x)``.

    Out-of-domain or complex evaluations (e.g. ``sqrt(-1)``) safely yield ``nan``.
    """
    try:
        raw_fn = sympy.lambdify(X_SYMBOL, expr, modules=["numpy"])
        # Quick smoke test on a single value to verify numpy supports all functions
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
    """Recursively unpack EmptySet/FiniteSet/Union of FiniteSets.

    Returns ``None`` if the set is symbolic/infinite/unevaluated (e.g., ConditionSet, ImageSet).
    """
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
    """Sort roots ascending by numerical value and deduplicate within ``tol``."""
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
            # Prefer exact symbolic representation over Float when duplicates occur
            prev_f, prev_r = deduped[-1]
            if not is_exact_symbolic(prev_r) and is_exact_symbolic(r):
                deduped[-1] = (rf, r)
    return [r for _, r in deduped]


def _is_valid_root(
    r_float: float,
    eval_scalar: Callable[[float], float],
    residual_tol: float = 1e-6,
) -> bool:
    """Confirm ``r_float`` is a genuine root rather than a pole/asymptote."""
    val = eval_scalar(r_float)
    if not math.isfinite(val) or abs(val) > residual_tol:
        return False
    # Check neighboring values are not blowing up (vertical asymptote guard)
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
    """Locate the real-domain boundary between an invalid point and a valid point."""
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
    """Dense multi-scale grid sampling + domain-boundary check + brentq refinement."""
    eval_scalar, eval_array = make_real_evaluators(expr)

    # Multi-resolution grid: global coverage + finer sampling near origin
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

    # 1. Exact or near-zero grid points
    finite_mask = np.isfinite(ys)
    if np.any(finite_mask) and np.all(np.abs(ys[finite_mask]) < 1e-11):
        return []
    near_zero_idx = np.where(finite_mask & (np.abs(ys) < 1e-9))[0]
    for idx in near_zero_idx:
        candidates.append(float(xs[idx]))

    # 2. Adjacent sign changes & domain-boundary transitions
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
            # Domain boundary (e.g. x = 0 for sqrt(x))
            boundary = (
                _bisect_domain_boundary(x0, x1, eval_scalar)
                if not math.isfinite(y0)
                else _bisect_domain_boundary(x1, x0, eval_scalar)
            )
            if _is_valid_root(boundary, eval_scalar, residual_tol=1e-5):
                candidates.append(boundary)

    # 3. Local minima of |y| to catch even-multiplicity tangent roots (e.g., x^2 = 0)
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

    # Filter & convert to SymPy representations
    roots: list[sympy.Expr] = []
    for cand in candidates:
        if cand < lo - 1e-9 or cand > hi + 1e-9:
            continue
        if not _is_valid_root(cand, eval_scalar, residual_tol=1e-5):
            continue
        # Snap exact zero if it truly is a root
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
    """Find real roots of ``expr(x) = 0`` using symbolic-first with numerical fallback.

    Returns ``(sorted_roots, used_numerical_fallback, warnings)``.
    """
    warnings: list[str] = []

    if expr.free_symbols == set():
        # Constant expression: either identically 0 or has no roots
        return [], False, warnings

    if restrict_to is not None:
        lo_expr, hi_expr = restrict_to
        lo_f, hi_f = expr_to_float(lo_expr), expr_to_float(hi_expr)
        domain: sympy.Set = sympy.Interval(lo_expr, hi_expr)
    else:
        lo_f, hi_f = float(search_range[0]), float(search_range[1])
        domain = sympy.S.Reals

    # Step 1: Symbolic solveset with hard timeout
    status, sol_set = run_timed_sympy("solveset", (expr, X_SYMBOL, domain), timeout=timeout)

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

    # Step 2: Numerical fallback via grid sampling + brentq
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

    # Case A: Explicit bounds provided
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

    # Case B: Auto-detect bounds via f(x) - g(x) = 0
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
