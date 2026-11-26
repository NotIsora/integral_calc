"""Automated test suite for the Solid of Revolution Volume Calculator."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import sympy
from scipy import integrate as sp_integrate

from core import (
    BoundResolutionError,
    InsufficientIntersectionsError,
    LatexParseError,
    calculate_solid_volume,
    parse_axis,
    parse_latex_constant,
    parse_latex_expr,
)
from core.visualizer import (
    create_2d_figure_plotly,
    create_3d_figure_plotly,
    export_matplotlib_plots,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Phase 4 Benchmark Test Cases (Analytical Ground Truth & Edge Cases)
# ---------------------------------------------------------------------------


def test_auto_bounds_polynomial():
    """f(x) = x, g(x) = x^2, omitted bounds -> [0, 1], V = 2*pi/15."""
    res = calculate_solid_volume("x", "x^2")
    assert res.bounds.mode == "auto"
    assert len(res.bounds.selected_intervals) == 1
    assert res.exact_volume == sympy.Rational(2, 15) * sympy.pi
    assert res.numeric_volume == pytest.approx(2 * math.pi / 15, rel=1e-9)
    assert not res.used_numerical_fallback
    assert res.warnings == []


def test_explicit_symbolic_bounds_trig():
    """f(x) = sin(x), g(x) = 0, a = 0, b = pi -> V = pi^2 / 2."""
    res = calculate_solid_volume(r"\sin(x)", "0", a_latex="0", b_latex=r"\pi", axis="y=0")
    assert res.bounds.mode == "explicit"
    assert res.exact_volume == sympy.pi**2 / 2
    assert res.numeric_volume == pytest.approx(math.pi**2 / 2, rel=1e-9)
    assert not res.used_numerical_fallback


def test_multiple_intersections_cubic_and_linear():
    """f(x) = x^3, g(x) = x, omitted bounds -> {-1, 0, 1}, splits at 0, V = 8*pi/21."""
    res = calculate_solid_volume("x^3", "x")
    assert res.bounds.mode == "auto"
    assert len(res.bounds.all_roots) == 3
    assert len(res.bounds.intervals) == 2
    assert res.exact_volume == sympy.Rational(8, 21) * sympy.pi
    assert res.numeric_volume == pytest.approx(8 * math.pi / 21, rel=1e-9)

    # Selecting a single enclosed sub-interval yields half the symmetric volume
    res_left = calculate_solid_volume("x^3", "x", interval_index=0)
    assert res_left.exact_volume == sympy.Rational(4, 21) * sympy.pi
    assert res_left.numeric_volume == pytest.approx(4 * math.pi / 21, rel=1e-9)


def test_transcendental_fallback():
    """f(x) = e^x, g(x) = 2x + 2, omitted bounds -> brentq root-finder + numerical quad."""
    res = calculate_solid_volume("e^x", "2x + 2")
    assert res.bounds.mode == "auto"
    assert res.used_numerical_fallback is True
    assert res.bounds.used_numerical_fallback is True
    assert len(res.bounds.all_roots) == 2

    r0 = float(sympy.N(res.bounds.all_roots[0]))
    r1 = float(sympy.N(res.bounds.all_roots[1]))
    assert r0 == pytest.approx(-0.768039047, abs=1e-5)
    assert r1 == pytest.approx(1.678346990, abs=1e-5)

    # Cross-check against independent scipy.integrate.quad calculation (axis y=0, both > 0 on [r0, r1])
    ref_vol, _ = sp_integrate.quad(
        lambda x: math.pi * abs((math.exp(x)) ** 2 - (2 * x + 2) ** 2),
        r0,
        r1,
        epsabs=1e-11,
        epsrel=1e-11,
    )
    assert res.numeric_volume == pytest.approx(ref_vol, rel=1e-6)


def test_axis_crossing_region_outer_envelope():
    """f(x) = x, g(x) = -1, a = 0, b = 2, y = 0 -> overlap warning + outer-envelope V = 10*pi/3."""
    res = calculate_solid_volume("x", "-1", a_latex="0", b_latex="2", axis="y=0")
    assert any("axis crossing" in w.lower() or "overlap" in w.lower() for w in res.warnings)
    assert all(sub.method == "envelope" for sub in res.sub_intervals)
    # Exact outer-envelope volume: pi * int_0^1 1 dx + pi * int_1^2 x^2 dx = pi + 7*pi/3 = 10*pi/3
    assert res.exact_volume == sympy.Rational(10, 3) * sympy.pi
    assert res.numeric_volume == pytest.approx(10 * math.pi / 3, rel=1e-9)


def test_unbounded_no_intersections_raises_clear_error():
    """f(x) = x^2 + 1, g(x) = 0, omitted bounds -> InsufficientIntersectionsError."""
    with pytest.raises(InsufficientIntersectionsError, match=r"No real intersections.*explicit bounds"):
        calculate_solid_volume("x^2 + 1", "0")


# ---------------------------------------------------------------------------
# Extended Parser, Domain, Axis, Fallback, Visualizer, and CLI Tests
# ---------------------------------------------------------------------------


def test_parser_sanitization_and_normalization():
    e1, _ = parse_latex_expr(r"$f(x) = \displaystyle \left(x^2\right) + 1$")
    assert sympy.simplify(e1 - (sympy.Symbol("x", real=True) ** 2 + 1)) == 0

    e2, _ = parse_latex_expr(r"\[y = \sqrt{t}\]")
    assert sympy.simplify(e2 - sympy.sqrt(sympy.Symbol("x", real=True))) == 0

    c_pi = parse_latex_constant(r"\frac{\pi}{2}")
    assert sympy.simplify(c_pi - sympy.pi / 2) == 0

    axis_type, axis_val = parse_axis(r"x = -\frac{1}{2}")
    assert axis_type == "vertical"
    assert sympy.simplify(axis_val + sympy.Rational(1, 2)) == 0


def test_parser_validation_errors():
    with pytest.raises(LatexParseError):
        parse_latex_expr("x + y")
    with pytest.raises(LatexParseError):
        parse_latex_expr(r"\unknownfunc(x)")
    with pytest.raises(LatexParseError):
        parse_latex_expr(r"\frac{1}{2")
    with pytest.raises(LatexParseError):
        parse_latex_constant("x + 1")
    with pytest.raises(BoundResolutionError):
        calculate_solid_volume("x", "0", a_latex="2", b_latex="1")
    with pytest.raises(BoundResolutionError):
        calculate_solid_volume("x", "0", a_latex="0", b_latex=None)


def test_domain_boundary_root_sqrt_and_quadratic():
    """f(x) = x^2, g(x) = sqrt(x) -> auto-detects [0, 1], V = 3*pi/10."""
    res = calculate_solid_volume("x^2", r"\sqrt{x}")
    assert res.exact_volume == sympy.Rational(3, 10) * sympy.pi
    assert res.numeric_volume == pytest.approx(3 * math.pi / 10, rel=1e-9)


def test_shifted_horizontal_axis():
    """f(x) = x, g(x) = x^2 around y = -1 -> pi * int_0^1 ((x+1)^2 - (x^2+1)^2) dx = 7*pi/15."""
    res = calculate_solid_volume("x", "x^2", axis="y=-1")
    assert res.exact_volume == sympy.Rational(7, 15) * sympy.pi
    assert res.numeric_volume == pytest.approx(7 * math.pi / 15, rel=1e-9)


def test_vertical_axis_cylindrical_shells():
    """f(x) = sqrt(x), g(x) = x^2 around x = 0 -> 2*pi * int_0^1 x*(sqrt(x)-x^2) dx = 3*pi/10."""
    res = calculate_solid_volume(r"\sqrt{x}", "x^2", axis="x=0")
    assert res.axis_type == "vertical"
    assert all(sub.method == "shell" for sub in res.sub_intervals)
    assert res.exact_volume == sympy.Rational(3, 10) * sympy.pi
    assert res.numeric_volume == pytest.approx(3 * math.pi / 10, rel=1e-9)


def test_vertical_axis_crossing_warning():
    """f(x) = 1 - x^2, g(x) = 0 on [-1, 1] around x = 0 -> splits at 0 and emits overlap warning."""
    res = calculate_solid_volume("1 - x^2", "0", axis="x=0")
    assert any("vertical axis" in w.lower() or "overlap" in w.lower() for w in res.warnings)
    # 2 * 2*pi * int_0^1 x*(1 - x^2) dx = 4*pi * (1/2 - 1/4) = pi
    assert res.exact_volume == sympy.pi
    assert res.numeric_volume == pytest.approx(math.pi, rel=1e-9)


def test_non_elementary_integral_quad_fallback():
    """f(x) = x^x, g(x) = 0 on [1, 2] has no elementary antiderivative -> scipy.integrate.quad fallback."""
    res = calculate_solid_volume("x^x", "0", a_latex="1", b_latex="2", axis="y=0")
    assert res.used_numerical_fallback is True
    assert res.exact_volume is None
    ref_vol, _ = sp_integrate.quad(lambda x: math.pi * (x**x) ** 2, 1.0, 2.0)
    assert res.numeric_volume == pytest.approx(ref_vol, rel=1e-6)


def test_visualizers_plotly_and_matplotlib(tmp_path: Path):
    res_h = calculate_solid_volume("x", "x^2", axis="y=0")
    fig2d = create_2d_figure_plotly(res_h)
    fig3d = create_3d_figure_plotly(res_h)
    assert len(fig2d.data) >= 3
    assert len(fig3d.data) >= 3

    res_v = calculate_solid_volume(r"\sqrt{x}", "x^2", axis="x=0")
    fig3d_v = create_3d_figure_plotly(res_v)
    assert len(fig3d_v.data) >= 3

    out_png = export_matplotlib_plots(res_h, tmp_path / "solid.png")
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_cli_flag_mode_and_json():
    cli_path = REPO_ROOT / "interfaces" / "cli.py"
    proc = subprocess.run(
        [sys.executable, str(cli_path), "--f", "x^2", "--g", r"\sqrt{x}", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["numeric_volume"] == pytest.approx(3 * math.pi / 10, rel=1e-9)
    assert payload["exact_volume_str"] == "3*pi/10"


def test_pure_latex_only_enforced():
    """Pure LaTeX is accepted while bare non-LaTeX function/constant strings are rejected."""
    for bare in ("sin(x)", "sqrt(x)", "pi", "ln(x)"):
        with pytest.raises(LatexParseError):
            parse_latex_expr(bare)

    for tex, expected in (
        (r"\sin(x)", sympy.sin(sympy.Symbol("x", real=True))),
        (r"\sqrt{x}", sympy.sqrt(sympy.Symbol("x", real=True))),
        (r"\pi", sympy.pi),
        (r"\ln(x)", sympy.log(sympy.Symbol("x", real=True))),
        (r"\log_{10}(x)", sympy.log(sympy.Symbol("x", real=True), 10)),
    ):
        parsed, _ = parse_latex_expr(tex)
        assert sympy.simplify(parsed - expected) == 0


def test_streamlit_app_renders_presets():
    from streamlit.testing.v1 import AppTest

    app_path = str(REPO_ROOT / "interfaces" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) >= 2
    assert len(at.latex) >= 4

    # Click "Axis-Crossing Region" preset (key='preset_4') and verify warning renders cleanly
    at.button(key="preset_4").click().run()
    assert not at.exception
    assert len(at.warning) >= 1

