"""Volume computation engine with sub-interval splitting and symbolic/numeric integration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import sympy
from scipy import integrate as sp_integrate

from core._worker import run_timed_sympy
from core.bounds import (
    BoundResolution,
    expr_to_float,
    find_real_roots,
    is_exact_symbolic,
    make_real_evaluators,
)
from core.exceptions import DomainError
from core.parser import X_SYMBOL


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
    """Render exact bounds symbolically and approximate floats concisely in LaTeX."""
    if is_exact_symbolic(expr):
        return sympy.latex(expr)
    return f"{expr_to_float(expr):.6g}"


def _format_sub_integral_latex(
    integrand: sympy.Expr,
    start: sympy.Expr,
    end: sympy.Expr,
    axis_type: Literal["horizontal", "vertical"],
) -> str:
    """Format a clean LaTeX definite integral factoring out pi or 2*pi."""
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
    """Detect real singularities of ``expr`` on ``[lo, hi]``."""
    lo_f, hi_f = expr_to_float(lo_expr), expr_to_float(hi_expr)
    domain = sympy.Interval(lo_expr, hi_expr)
    found: list[float] = []

    status, sing_set = run_timed_sympy("singularities", (expr, X_SYMBOL, domain), timeout=min(timeout, 2.0))
    if status == "ok" and sing_set is not None and sing_set is not sympy.EmptySet:
        if isinstance(sing_set, sympy.FiniteSet):
            for s in sing_set:
                try:
                    found.append(expr_to_float(s))
                except ValueError:
                    pass

    # Also check denominator roots (catches poles like 1/x, tan(x)=sin/cos, sec(x)=1/cos)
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

    # Deduplicate sorted singularities
    found.sort()
    deduped: list[float] = []
    for s in found:
        if not deduped or abs(s - deduped[-1]) > 1e-6:
            deduped.append(s)
    return deduped


def _is_non_integrable_pole(integrand: sympy.Expr, pole_x: float, lo_f: float, hi_f: float) -> bool:
    """Heuristically verify if ``integrand`` diverges non-integrably near ``pole_x``.

    For a non-integrable pole of order >= 1 (e.g. 1/x^2 or tan^2(x)),
    ``delta * |integrand(pole_x ± delta)|`` stays bounded away from 0 or grows as ``delta -> 0``.
    """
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
        # For order p >= 1 pole: v(1e-6) / v(1e-4) >= 90 and 1e-6 * v2 is large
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
    """Find all interior split points strictly inside ``(lo, hi)``."""
    lo_f = expr_to_float(lo_expr)
    hi_f = expr_to_float(hi_expr)
    eps = 1e-7 * max(1.0, abs(hi_f - lo_f))

    targets: list[sympy.Expr] = [f - g]
    if axis_type == "horizontal":
        # Split at curve-axis intersections AND equal-distance envelope crossings (|f-c| == |g-c|)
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
        except Exception:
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
            # Prefer exact symbolic endpoints/splits over Float
            if not is_exact_symbolic(deduped[-1][1]) and is_exact_symbolic(pe):
                deduped[-1] = (pf, pe)

    # Ensure exact start and end boundaries are preserved
    deduped[0] = (lo_f, lo_expr)
    deduped[-1] = (hi_f, hi_expr)
    return [p[1] for p in deduped], vertical_crosses


def _sample_midpoint_values(
    f_eval,
    g_eval,
    x0: float,
    x1: float,
) -> tuple[float, float, float]:
    """Sample a valid interior point in ``(x0, x1)`` where both ``f`` and ``g`` are real."""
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
    """Numerically integrate ``integrand`` on ``[x0, x1]`` with scipy.integrate.quad."""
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
    """Integrate a smooth non-negative integrand on ``[start, end]``.

    Returns ``(exact_expr, numeric_val, numeric_err, used_fallback, warning)``.
    """
    if allow_symbolic and is_exact_symbolic(start) and is_exact_symbolic(end):
        status, res = run_timed_sympy("integrate", (integrand, X_SYMBOL, start, end), timeout=timeout)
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

        # Symbolic returned unevaluated Integral or non-real branch -> fallback to quad
        num_val, num_err = _quad_integrate(integrand, start_f, end_f)
        return (
            None,
            num_val,
            num_err,
            True,
            f"Symbolic antiderivative unavailable on [{start_f:g}, {end_f:g}]; used scipy.integrate.quad.",
        )

    # Numerical endpoints (from numerical root-finding) -> direct high-precision quad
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

        # Verify domain validity across the interval
        probe_x = np.linspace(lo_f, hi_f, 25)[1:-1]
        if probe_x.size > 0:
            f_vals = f_arr(probe_x)
            g_vals = g_arr(probe_x)
            if not np.any(np.isfinite(f_vals) & np.isfinite(g_vals)):
                raise DomainError(
                    f"f(x) or g(x) is undefined (non-real) over the interval [{lo_f:g}, {hi_f:g}]."
                )

        # Check for singularities inside the interval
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
                    # Curves lie on opposite sides of y = c -> self-overlapping region
                    axis_crossing = True
                    method: Literal["washer", "disk", "envelope", "shell"] = "envelope"
                    if not axis_crossing_warned:
                        warnings.append(
                            f"Axis crossing detected: f(x) and g(x) lie on opposite sides of y = {c_f:g}. "
                            "The revolving region overlaps itself; computing the true swept volume using the outer-radius envelope."
                        )
                        axis_crossing_warned = True
                    if abs(rf) >= abs(rg):
                        integrand = sympy.pi * (f - axis_val) ** 2
                    else:
                        integrand = sympy.pi * (g - axis_val) ** 2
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

            # Guard against non-integrable poles inside this sub-interval before calling quad/integrate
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

    # Deduplicate warning messages while preserving order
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
