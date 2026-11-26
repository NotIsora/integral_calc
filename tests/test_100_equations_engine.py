"""100-equation Python engine verification against an independent quadrature oracle."""

from __future__ import annotations

import math

import pytest
import sympy
from scipy import integrate as sp_integrate

from core import VolumeResult, calculate_solid_volume
from core.bounds import expr_to_float, make_real_evaluators
from core.visualizer import create_2d_figure_plotly, create_3d_figure_plotly
from tests.equation_corpus import EQUATION_CORPUS, EquationCase


def _independent_oracle_volume(result: VolumeResult) -> float:
    """Independently compute the geometric volume via scipy.integrate.quad.

    Evaluates the raw geometric formula directly on each sub-interval split
    without reusing the engine's symbolic integrand construction.
    """
    f_eval, _ = make_real_evaluators(result.f_expr)
    g_eval, _ = make_real_evaluators(result.g_expr)
    c = expr_to_float(result.axis_val)

    def integrand_h(x: float) -> float:
        rf = f_eval(x) - c
        rg = g_eval(x) - c
        if rf * rg < 0.0:
            return math.pi * max(rf * rf, rg * rg)
        return math.pi * abs(rf * rf - rg * rg)

    def integrand_v(x: float) -> float:
        return 2.0 * math.pi * abs(x - c) * abs(f_eval(x) - g_eval(x))

    fn = integrand_h if result.axis_type == "horizontal" else integrand_v

    total = 0.0
    for sub in result.sub_intervals:
        val, _ = sp_integrate.quad(fn, sub.start_float, sub.end_float, limit=200, epsabs=1e-9, epsrel=1e-9)
        total += val
    return total


@pytest.mark.parametrize("case", EQUATION_CORPUS, ids=lambda c: c.case_id)
def test_equation_engine_and_oracle(case: EquationCase):
    if case.expected_error is not None:
        with pytest.raises(case.expected_error):
            calculate_solid_volume(
                f_latex=case.f_latex,
                g_latex=case.g_latex,
                a_latex=case.a_latex,
                b_latex=case.b_latex,
                axis=case.axis,
                search_range=case.search_range,
                symbolic_timeout=3.0,
            )
        return

    result = calculate_solid_volume(
        f_latex=case.f_latex,
        g_latex=case.g_latex,
        a_latex=case.a_latex,
        b_latex=case.b_latex,
        axis=case.axis,
        search_range=case.search_range,
        symbolic_timeout=3.0,
    )

    assert math.isfinite(result.numeric_volume)
    assert result.numeric_volume > 0.0

    # Check exact symbolic expectation if specified
    if case.expected_exact is not None:
        expected_float = float(sympy.N(case.expected_exact, 30))
        assert result.numeric_volume == pytest.approx(expected_float, rel=1e-6)
        if result.exact_volume is not None:
            diff_val = float(sympy.N(sympy.simplify(result.exact_volume - case.expected_exact), 30))
            assert abs(diff_val) < 1e-8

    # If engine produced an exact symbolic volume, verify it matches numeric_volume
    if result.exact_volume is not None:
        exact_f = float(sympy.N(result.exact_volume, 30))
        assert result.numeric_volume == pytest.approx(exact_f, rel=1e-7)

    # Cross-check against completely independent quadrature oracle
    oracle_vol = _independent_oracle_volume(result)
    assert result.numeric_volume == pytest.approx(oracle_vol, rel=case.rel_tol, abs=1e-6)

    # Verify expected warnings
    if case.expect_warning_substr is not None:
        assert any(case.expect_warning_substr.lower() in w.lower() for w in result.warnings), (
            f"Expected warning containing {case.expect_warning_substr!r}, got {result.warnings!r}"
        )

    # Verify Plotly 2D & 3D visualizations build cleanly
    fig2d = create_2d_figure_plotly(result, n_points=120)
    fig3d = create_3d_figure_plotly(result, n_x=25, n_theta=24)
    assert len(fig2d.data) >= 3
    assert len(fig3d.data) >= 3
