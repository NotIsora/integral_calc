"""Core mathematical engine for the Solid of Revolution Volume Calculator."""

from __future__ import annotations

from core.bounds import BoundResolution, resolve_bounds
from core.exceptions import (
    BoundResolutionError,
    CalculatorError,
    DomainError,
    InsufficientIntersectionsError,
    LatexParseError,
)
from core.integrator import SubIntervalResult, VolumeResult, compute_volume
from core.parser import X_SYMBOL, parse_axis, parse_latex_constant, parse_latex_expr, sanitize_latex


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


__all__ = [
    "BoundResolution",
    "BoundResolutionError",
    "CalculatorError",
    "DomainError",
    "InsufficientIntersectionsError",
    "LatexParseError",
    "SubIntervalResult",
    "VolumeResult",
    "X_SYMBOL",
    "calculate_solid_volume",
    "compute_volume",
    "parse_axis",
    "parse_latex_constant",
    "parse_latex_expr",
    "resolve_bounds",
    "sanitize_latex",
]
