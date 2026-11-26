"""Independent 3-tier mathematical oracle for verifying Solid of Revolution volumes.

This module intentionally does NOT import ``core.bounds`` or ``core.integrator`` so
verification never shares bugs with the implementation under test.
"""

from __future__ import annotations

import math
from typing import Callable

import mpmath as mp
import numpy as np
import sympy
from scipy import integrate as sp_integrate
from scipy import optimize

X = sympy.Symbol("x", real=True)


def _eval_callable(expr: sympy.Expr) -> Callable[[float], float]:
    fn = sympy.lambdify(X, expr, modules=["numpy"])

    def _call(x_val: float) -> float:
        try:
            with np.errstate(all="ignore"):
                out = fn(float(x_val))
            if np.iscomplexobj(out):
                c = complex(out)
                if abs(c.imag) > 1e-10:
                    return float("nan")
                val = float(c.real)
            else:
                val = float(out)
            return val if math.isfinite(val) else float("nan")
        except Exception:  # noqa: BLE001
            try:
                c = complex(sympy.N(expr.subs(X, float(x_val)), 25))
                if abs(c.imag) > 1e-10 or not math.isfinite(c.real):
                    return float("nan")
                return float(c.real)
            except Exception:  # noqa: BLE001
                return float("nan")

    return _call


def oracle_find_roots_in_interval(
    expr: sympy.Expr,
    lo: float,
    hi: float,
    n_grid: int = 2001,
) -> list[float]:
    """Independently find real roots of ``expr = 0`` inside ``[lo, hi]``."""
    if not expr.free_symbols:
        return []

    fn = _eval_callable(expr)
    xs = np.linspace(lo, hi, n_grid)
    ys = np.array([fn(float(v)) for v in xs], dtype=float)
    roots: list[float] = []

    for i, y in enumerate(ys):
        if math.isfinite(y) and abs(y) < 1e-10:
            roots.append(float(xs[i]))

    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if math.isfinite(y0) and math.isfinite(y1) and y0 * y1 < 0.0:
            try:
                r = optimize.brentq(fn, float(xs[i]), float(xs[i + 1]), xtol=1e-13, rtol=1e-13)
                if math.isfinite(fn(float(r))) and abs(fn(float(r))) < 1e-6:
                    roots.append(float(r))
            except (ValueError, RuntimeError):
                pass

    roots.sort()
    deduped: list[float] = []
    for r in roots:
        if not deduped or abs(r - deduped[-1]) > 1e-7:
            deduped.append(r)
    return deduped


def oracle_volume_numeric(
    f_expr: sympy.Expr,
    g_expr: sympy.Expr,
    a_val: float,
    b_val: float,
    axis_type: str = "horizontal",
    axis_c: float = 0.0,
) -> float:
    """Tier 1 independent quadrature oracle on ``[a_val, b_val]``."""
    if abs(b_val - a_val) < 1e-15:
        return 0.0
    if sympy.simplify(f_expr - g_expr) == 0:
        return 0.0

    f_fn = _eval_callable(f_expr)
    g_fn = _eval_callable(g_expr)

    # Collect interior split points independently
    pts = [float(a_val), float(b_val)]
    targets = [f_expr - g_expr]
    if axis_type == "horizontal":
        targets.extend([f_expr - axis_c, g_expr - axis_c, (f_expr - axis_c) + (g_expr - axis_c)])
    elif axis_type == "vertical":
        if a_val < axis_c < b_val:
            pts.append(float(axis_c))

    for tgt in targets:
        for r in oracle_find_roots_in_interval(tgt, float(a_val), float(b_val)):
            if a_val + 1e-9 < r < b_val - 1e-9:
                pts.append(r)

    pts.sort()
    clean_pts: list[float] = []
    for p in pts:
        if not clean_pts or abs(p - clean_pts[-1]) > 1e-8:
            clean_pts.append(p)
    clean_pts[0] = float(a_val)
    clean_pts[-1] = float(b_val)

    total = 0.0
    for i in range(len(clean_pts) - 1):
        s0, s1 = clean_pts[i], clean_pts[i + 1]
        if s1 - s0 <= 1e-13:
            continue
        mid = 0.5 * (s0 + s1)
        if axis_type == "horizontal":
            rf_m = f_fn(mid) - axis_c
            rg_m = g_fn(mid) - axis_c
            if rf_m * rg_m < -1e-11:
                def integrand(x: float) -> float:
                    return math.pi * max((f_fn(x) - axis_c) ** 2, (g_fn(x) - axis_c) ** 2)
            else:
                def integrand(x: float) -> float:
                    return math.pi * abs((f_fn(x) - axis_c) ** 2 - (g_fn(x) - axis_c) ** 2)
        else:
            def integrand(x: float) -> float:
                return 2.0 * math.pi * abs(x - axis_c) * abs(f_fn(x) - g_fn(x))

        val, _ = sp_integrate.quad(integrand, s0, s1, epsabs=1e-12, epsrel=1e-12, limit=300)
        total += float(val)
    return total


def oracle_washer_dy(
    outer_x_of_y: Callable[[float], float],
    inner_x_of_y: Callable[[float], float],
    y_lo: float,
    y_hi: float,
    x_axis: float = 0.0,
) -> float:
    """Independent Washer-method integral in dy around vertical axis ``x = x_axis``."""
    val, _ = sp_integrate.quad(
        lambda y: math.pi * abs((outer_x_of_y(y) - x_axis) ** 2 - (inner_x_of_y(y) - x_axis) ** 2),
        y_lo,
        y_hi,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=300,
    )
    return float(val)


def oracle_pappus_oblique(
    f_expr: sympy.Expr,
    g_expr: sympy.Expr,
    a_val: float,
    b_val: float,
    A: float,
    B: float,
    C: float,
) -> float:
    """Pappus formula for oblique axis ``A*x + B*y + C = 0`` (region on one side)."""
    f_fn = _eval_callable(f_expr)
    g_fn = _eval_callable(g_expr)
    denom = math.hypot(A, B)

    def integrand(x: float) -> float:
        fx, gx = f_fn(x), g_fn(x)
        return (2.0 * math.pi / denom) * abs(fx - gx) * abs(A * x + B * 0.5 * (fx + gx) + C)

    val, _ = sp_integrate.quad(integrand, a_val, b_val, epsabs=1e-12, epsrel=1e-12, limit=300)
    return float(val)


def is_numeric_match(actual: float, expected: float) -> bool:
    """Section 5 Tier 1 pass criterion: |actual - expected| <= max(1e-8, 1e-6 * |expected|)."""
    return abs(actual - expected) <= max(1e-8, 1e-6 * abs(expected))


def is_symbolic_match(actual_expr: sympy.Expr, expected_expr: sympy.Expr) -> bool:
    """Tier 2 symbolic equivalence check via simplify + 30-digit mpmath fallback."""
    try:
        diff = sympy.simplify(actual_expr - expected_expr)
        if diff == 0:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        mp.mp.dps = 35
        a_val = mp.mpc(complex(sympy.N(actual_expr, 35)))
        e_val = mp.mpc(complex(sympy.N(expected_expr, 35)))
        return abs(a_val - e_val) <= mp.mpf("1e-20")
    except Exception:  # noqa: BLE001
        return False
