"""Generate the 320-case JSON dataset ``tests/datasets/revolution_300.json``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import sympy

from tests.oracle import (
    X,
    is_numeric_match,
    oracle_find_roots_in_interval,
    oracle_pappus_oblique,
    oracle_volume_numeric,
    oracle_washer_dy,
)

OUT_PATH = Path(__file__).resolve().parent / "datasets" / "revolution_300.json"

pi = sympy.pi
E = sympy.E
sqrt = sympy.sqrt
sin = sympy.sin
cos = sympy.cos
tan = sympy.tan
sec = sympy.sec
asin = sympy.asin
acos = sympy.acos
atan = sympy.atan
exp = sympy.exp
log = sympy.log
sinh = sympy.sinh
cosh = sympy.cosh
tanh = sympy.tanh
Abs = sympy.Abs


def _make_case(
    cid: str,
    category: str,
    f_latex: str,
    g_latex: str,
    f_sym: sympy.Expr | None,
    g_sym: sympy.Expr | None,
    a_latex: str | None = None,
    b_latex: str | None = None,
    a_val: float | None = None,
    b_val: float | None = None,
    bound_mode: str = "explicit",
    axis: str = "y=0",
    axis_type: str = "horizontal",
    axis_c: float = 0.0,
    expected_status: str = "ok",
    expected_method: str = "washer",
    expected_exact_sym: sympy.Expr | None = None,
    tags: list[str] | None = None,
    notes: str = "",
    timeout_sec: float = 5.0,
) -> dict:
    expected_numeric: float | None = None
    if expected_status in ("ok", "warning_self_intersect") and f_sym is not None and g_sym is not None:
        if bound_mode == "explicit" and a_val is not None and b_val is not None:
            expected_numeric = oracle_volume_numeric(f_sym, g_sym, a_val, b_val, axis_type=axis_type, axis_c=axis_c)
        elif bound_mode == "auto":
            roots = oracle_find_roots_in_interval(f_sym - g_sym, -50.0, 50.0, n_grid=4001)
            assert len(roots) >= 2, f"{cid}: auto oracle found <2 roots ({roots})"
            expected_numeric = sum(
                oracle_volume_numeric(f_sym, g_sym, roots[i], roots[i + 1], axis_type=axis_type, axis_c=axis_c)
                for i in range(len(roots) - 1)
            )
    elif expected_exact_sym is not None:
        expected_numeric = float(sympy.N(expected_exact_sym, 25))

    if expected_exact_sym is not None and expected_numeric is not None:
        ex_f = float(sympy.N(expected_exact_sym, 25))
        assert is_numeric_match(ex_f, expected_numeric), (
            f"{cid}: expected_exact={expected_exact_sym} ({ex_f}) != oracle={expected_numeric}"
        )

    return {
        "id": cid,
        "category": category,
        "f_latex": f_latex,
        "g_latex": g_latex,
        "a": a_latex,
        "b": b_latex,
        "bound_mode": bound_mode,
        "axis": axis,
        "expected_status": expected_status,
        "expected_method": expected_method,
        "expected_exact_sympy": str(expected_exact_sym) if expected_exact_sym is not None else None,
        "expected_numeric": expected_numeric,
        "timeout_sec": timeout_sec,
        "tags": tags or [],
        "notes": notes,
    }


def build_dataset() -> list[dict]:
    cases: list[dict] = []

    # =========================================================================
    # GROUP 1: Horizontal Axis Ox (y=0) — 55 cases
    # =========================================================================
    # 1.1 Polynomials (12)
    poly_11 = [
        ("G1_001", "x + 1", "x^2 + 2", X + 1, X**2 + 2, "0", "2", 0.0, 2.0, pi * sympy.Rational(82, 5), "Seed 1.1"),
        ("G1_002", "3", "0", sympy.Integer(3), sympy.Integer(0), "0", "4", 0.0, 4.0, 36 * pi, "Cylinder"),
        ("G1_003", "4", "2", sympy.Integer(4), sympy.Integer(2), "1", "5", 1.0, 5.0, 48 * pi, "Hollow cylinder"),
        ("G1_004", "x + 1", "0", X + 1, sympy.Integer(0), "0", "3", 0.0, 3.0, 21 * pi, "Frustum of cone"),
        ("G1_005", "2x + 1", "x", 2 * X + 1, X, "0", "2", 0.0, 2.0, 18 * pi, "Linear washer"),
        ("G1_006", "x^2 + 1", "1", X**2 + 1, sympy.Integer(1), "0", "2", 0.0, 2.0, pi * sympy.Rational(176, 15), "Parabola washer"),
        ("G1_007", "x^2 + 2", "x", X**2 + 2, X, "0", "1", 0.0, 1.0, pi * sympy.Rational(26, 5), "Quadratic above line"),
        ("G1_008", "x^3 + 1", "0", X**3 + 1, sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(23, 14), "Cubic disk"),
        ("G1_009", "x^3 + 2", "x + 1", X**3 + 2, X + 1, "0", "1", 0.0, 1.0, pi * sympy.Rational(59, 21), "Cubic washer"),
        ("G1_010", "x^4 + 1", "1", X**4 + 1, sympy.Integer(1), "0", "1", 0.0, 1.0, pi * sympy.Rational(23, 45), "Quartic washer"),
        ("G1_011", "x^5 + 1", "0", X**5 + 1, sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(47, 33), "Quintic disk"),
        ("G1_012", "x^2 + x + 1", "x", X**2 + X + 1, X, "-1", "1", -1.0, 1.0, pi * sympy.Rational(61, 15), "Quadratic vs linear"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in poly_11:
        meth = "disk" if gl == "0" else "washer"
        cases.append(_make_case(cid, "1.1_ox_polynomial", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", meth, ex, ["ox", "polynomial"], note))

    # 1.2 Radicals & Fractional Powers (10)
    rad_12 = [
        ("G1_013", r"\sqrt{4 - x^2}", "1", sqrt(4 - X**2), sympy.Integer(1), r"-\sqrt{3}", r"\sqrt{3}", -math.sqrt(3), math.sqrt(3), 4 * sqrt(3) * pi, "Seed 1.2 napkin ring"),
        ("G1_014", r"\sqrt{x}", "0", sqrt(X), sympy.Integer(0), "0", "4", 0.0, 4.0, 8 * pi, "Paraboloid disk"),
        ("G1_015", r"\sqrt{9 - x^2}", "0", sqrt(9 - X**2), sympy.Integer(0), "-3", "3", -3.0, 3.0, 36 * pi, "Sphere R=3"),
        ("G1_016", r"\sqrt{9 - x^2}", "0", sqrt(9 - X**2), sympy.Integer(0), "1", "3", 1.0, 3.0, pi * sympy.Rational(28, 3), "Spherical cap"),
        ("G1_017", r"x^{1/3}", "0", X ** sympy.Rational(1, 3), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(3, 5), "Cube root"),
        ("G1_018", r"x^{3/2}", "0", X ** sympy.Rational(3, 2), sympy.Integer(0), "0", "2", 0.0, 2.0, 4 * pi, "Power 3/2"),
        ("G1_019", r"\sqrt{x^2 + 1}", "1", sqrt(X**2 + 1), sympy.Integer(1), "0", "3", 0.0, 3.0, 9 * pi, "Hyperboloid washer"),
        ("G1_020", r"\sqrt{x + 2}", "1", sqrt(X + 2), sympy.Integer(1), "0", "2", 0.0, 2.0, 4 * pi, "Shifted sqrt"),
        ("G1_021", r"2\sqrt{x}", r"\sqrt{x}", 2 * sqrt(X), sqrt(X), "0", "2", 0.0, 2.0, 6 * pi, "Scaled sqrts"),
        ("G1_022", r"\sqrt{16 - x^2}", "2", sqrt(16 - X**2), sympy.Integer(2), "-2", "2", -2.0, 2.0, pi * sympy.Rational(128, 3), "Sphere minus cylinder"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in rad_12:
        meth = "disk" if gl == "0" else "washer"
        cases.append(_make_case(cid, "1.2_ox_radical", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", meth, ex, ["ox", "radical"], note))

    # 1.3 Trig & Inverse Trig (11)
    trig_13 = [
        ("G1_023", r"\sec(x)", "1", sec(X), sympy.Integer(1), "0", r"\frac{\pi}{4}", 0.0, math.pi / 4, pi * (1 - pi / 4), "Seed 1.3 secant"),
        ("G1_024", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, pi**2 / 2, "Sine arch"),
        ("G1_025", r"\cos(x)", "0", cos(X), sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, pi**2 / 4, "Cosine quarter"),
        ("G1_026", r"\tan(x)", "0", tan(X), sympy.Integer(0), "0", r"\frac{\pi}{4}", 0.0, math.pi / 4, pi * (1 - pi / 4), "Tangent disk"),
        ("G1_027", r"\sin^2(x)", "0", sin(X)**2, sympy.Integer(0), "0", r"\pi", 0.0, math.pi, 3 * pi**2 / 8, "Sine squared"),
        ("G1_028", r"\cos^2(x)", "0", cos(X)**2, sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, 3 * pi**2 / 16, "Cosine squared"),
        ("G1_029", r"2 + \sin(x)", "1", 2 + sin(X), sympy.Integer(1), "0", r"\pi", 0.0, math.pi, pi * (8 + 7 * pi / 2), "Shifted sine washer"),
        ("G1_030", r"\arctan(x)", "0", atan(X), sympy.Integer(0), "0", "1", 0.0, 1.0, None, "Arctan disk"),
        ("G1_031", r"\arcsin(x)", "0", asin(X), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (pi**2 / 4 - 2), "Arcsin disk"),
        ("G1_032", r"\arccos(x)", "0", acos(X), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (pi**2 / 4 - 2) if False else None, "Arccos disk"),
        ("G1_033", r"1 + \cos(x)", "0", 1 + cos(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, 3 * pi**2 / 2, "1+cos arch"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in trig_13:
        meth = "disk" if gl == "0" else "washer"
        cases.append(_make_case(cid, "1.3_ox_trig", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", meth, ex, ["ox", "trig"], note))

    # 1.4 Exponential & Hyperbolic (8)
    exp_14 = [
        ("G1_034", r"\cosh(x)", r"\sinh(x)", cosh(X), sinh(X), "0", "1", 0.0, 1.0, pi, "Seed 1.4 hyperbolic identity"),
        ("G1_035", "e^x", "0", exp(X), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (E**2 - 1) / 2, "Exponential disk"),
        ("G1_036", "e^{-x}", "0", exp(-X), sympy.Integer(0), "0", "2", 0.0, 2.0, pi * (1 - exp(-4)) / 2, "Decaying exp"),
        ("G1_037", "2^x", "1", 2**X, sympy.Integer(1), "0", "2", 0.0, 2.0, pi * (15 / (2 * log(2)) - 2), "Base 2 exp"),
        ("G1_038", r"\cosh(x)", "0", cosh(X), sympy.Integer(0), "-1", "1", -1.0, 1.0, pi * (1 + sinh(2) / 2) * 2 if False else None, "Catenary solid"),
        ("G1_039", r"\sinh(x)", "0", sinh(X), sympy.Integer(0), "0", "2", 0.0, 2.0, None, "Sinh disk"),
        ("G1_040", "e^x", "e^{-x}", exp(X), exp(-X), "0", "1", 0.0, 1.0, None, "Exp washer"),
        ("G1_041", r"\tanh(x)", "0", tanh(X), sympy.Integer(0), "0", "2", 0.0, 2.0, pi * (2 - tanh(2)), "Tanh disk"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in exp_14:
        meth = "disk" if gl == "0" else "washer"
        cases.append(_make_case(cid, "1.4_ox_exp_hyp", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", meth, ex, ["ox", "exp_hyp"], note))

    # 1.5 Logarithm & Rational (8)
    rat_15 = [
        ("G1_042", r"\ln(x)", r"\frac{1}{x}", log(X), 1 / X, "e", "e^2", math.e, math.e**2, None, "Seed 1.5 ln vs 1/x"),
        ("G1_043", r"\ln(x)", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, pi * (E - 2), "Ln disk"),
        ("G1_044", r"\frac{1}{x}", "0", 1 / X, sympy.Integer(0), "1", "3", 1.0, 3.0, pi * sympy.Rational(2, 3), "Gabriel finite"),
        ("G1_045", r"\frac{1}{1+x^2}", "0", 1 / (1 + X**2), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (pi / 4 + sympy.Rational(1, 2)) / 2, "Lorentzian"),
        ("G1_046", r"\frac{1}{\sqrt{1-x^2}}", "0", 1 / sqrt(1 - X**2), sympy.Integer(0), "0", r"\frac{1}{2}", 0.0, 0.5, pi * log(3) / 2, "1/sqrt(1-x^2)"),
        ("G1_047", r"\frac{1}{x+1}", "0", 1 / (X + 1), sympy.Integer(0), "0", "2", 0.0, 2.0, pi * sympy.Rational(2, 3), "Shifted reciprocal"),
        ("G1_048", r"\frac{1}{x}", r"\frac{1}{x^2}", 1 / X, 1 / X**2, "1", "2", 1.0, 2.0, pi * sympy.Rational(5, 24), "Rational washer"),
        ("G1_049", r"\frac{x}{x^2+1}", "0", X / (X**2 + 1), sympy.Integer(0), "0", "2", 0.0, 2.0, pi * (-2 + 5 * atan(2)) / 10, "Rational peak"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in rat_15:
        meth = "disk" if gl == "0" else "washer"
        cases.append(_make_case(cid, "1.5_ox_log_rat", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", meth, ex, ["ox", "log_rat"], note))

    # 1.6 Mixed Functions (6)
    mix_16 = [
        ("G1_050", r"x e^{-x}", "0", X * exp(-X), sympy.Integer(0), "0", "2", 0.0, 2.0, None, "IBP x*exp(-x)"),
        ("G1_051", r"x \sin(x)", "0", X * sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, None, "IBP x*sin(x)"),
        ("G1_052", r"e^x \cos(x)", "0", exp(X) * cos(X), sympy.Integer(0), "0", r"\frac{\pi}{4}", 0.0, math.pi / 4, None, "IBP exp*cos"),
        ("G1_053", "|x| + 1", "0", Abs(X) + 1, sympy.Integer(0), "-1", "1", -1.0, 1.0, pi * sympy.Rational(14, 3), "Abs + 1"),
        ("G1_054", r"x \ln(x)", "0", X * log(X), sympy.Integer(0), "1", "e", 1.0, math.e, None, "IBP x*ln(x)"),
        ("G1_055", r"\sqrt{x} e^{-x}", "0", sqrt(X) * exp(-X), sympy.Integer(0), "0", "1", 0.0, 1.0, None, "Mixed sqrt*exp"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in mix_16:
        cases.append(_make_case(cid, "1.6_ox_mixed", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", ex, ["ox", "mixed"], note))

    # =========================================================================
    # GROUP 2: Vertical Axis Oy (x=0) — 45 cases
    # =========================================================================
    # 2.1 Standard Shell x >= 0 (17)
    shell_21 = [
        ("G2_001", "x + 1", "x^2 + 2", X + 1, X**2 + 2, "0", "2", 0.0, 2.0, pi * sympy.Rational(20, 3), "Seed 2.1"),
        ("G2_002", "4 - x^2", "0", 4 - X**2, sympy.Integer(0), "0", "2", 0.0, 2.0, 8 * pi, "Paraboloid shell"),
        ("G2_003", r"\sqrt{x}", "0", sqrt(X), sympy.Integer(0), "0", "4", 0.0, 4.0, pi * sympy.Rational(128, 5), "Sqrt shell"),
        ("G2_004", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, 2 * pi**2, "Sine shell"),
        ("G2_005", r"\cos(x)", "0", cos(X), sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, 2 * pi * (pi / 2 - 1), "Cosine shell"),
        ("G2_006", "e^{-x^2}", "0", exp(-(X**2)), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (1 - exp(-1)), "Gaussian shell"),
        ("G2_007", "e^{-x}", "0", exp(-X), sympy.Integer(0), "0", "1", 0.0, 1.0, 2 * pi * (1 - 2 / E), "Exp shell"),
        ("G2_008", r"\ln(x + 1)", "0", log(X + 1), sympy.Integer(0), "0", "1", 0.0, 1.0, pi / 2, "Ln(x+1) shell"),
        ("G2_009", r"\frac{1}{1+x^2}", "0", 1 / (1 + X**2), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * log(2), "Lorentzian shell"),
        ("G2_010", r"\frac{1}{x}", "0", 1 / X, sympy.Integer(0), "1", "3", 1.0, 3.0, 4 * pi, "1/x shell"),
        ("G2_011", "x^2", "x^3", X**2, X**3, "0", "1", 0.0, 1.0, pi * sympy.Rational(1, 10), "x^2 vs x^3 shell"),
        ("G2_012", r"\sqrt{1-x^2}", "0", sqrt(1 - X**2), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(2, 3), "Hemisphere shell"),
        ("G2_013", "3", "1", sympy.Integer(3), sympy.Integer(1), "1", "4", 1.0, 4.0, 30 * pi, "Cylindrical tube shell"),
        ("G2_014", "x^2 + 1", "x", X**2 + 1, X, "0", "2", 0.0, 2.0, pi * sympy.Rational(20, 3), "Quadratic vs linear shell"),
        ("G2_015", r"\arctan(x)", "0", atan(X), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (pi / 2 - 1), "Arctan shell"),
        ("G2_016", r"\cosh(x)", "1", cosh(X), sympy.Integer(1), "0", "1", 0.0, 1.0, None, "Cosh - 1 shell"),
        ("G2_017", r"e^{x}", "1", exp(X), sympy.Integer(1), "0", "1", 0.0, 1.0, pi, "e^x - 1 shell"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in shell_21:
        cases.append(_make_case(cid, "2.1_oy_shell_pos", fl, gl, fs, gs, al, bl, av, bv, "explicit", "x=0", "vertical", 0.0, "ok", "shell", ex, ["oy", "shell"], note))

    # 2.2 Left of Oy, x <= 0 (10)
    shell_22 = [
        ("G2_018", "x^2", "0", X**2, sympy.Integer(0), "-2", "-1", -2.0, -1.0, pi * sympy.Rational(15, 2), "Seed 2.2 left x<=0"),
        ("G2_019", "4 - x^2", "0", 4 - X**2, sympy.Integer(0), "-2", "0", -2.0, 0.0, 8 * pi, "Symmetric left paraboloid"),
        ("G2_020", "-x", "0", -X, sympy.Integer(0), "-3", "-1", -3.0, -1.0, pi * sympy.Rational(52, 3), "Linear left"),
        ("G2_021", "e^x", "0", exp(X), sympy.Integer(0), "-2", "0", -2.0, 0.0, None, "Exp on [-2, 0]"),
        ("G2_022", r"\cos(x)", "0", cos(X), sympy.Integer(0), r"-\frac{\pi}{2}", "0", -math.pi / 2, 0.0, 2 * pi * (pi / 2 - 1), "Cos on [-pi/2, 0]"),
        ("G2_023", "x^2 + 1", "1", X**2 + 1, sympy.Integer(1), "-2", "0", -2.0, 0.0, 8 * pi, "Parabola left"),
        ("G2_024", "5", "2", sympy.Integer(5), sympy.Integer(2), "-3", "-1", -3.0, -1.0, 24 * pi, "Tube left"),
        ("G2_025", r"\frac{1}{1+x^2}", "0", 1 / (1 + X**2), sympy.Integer(0), "-1", "0", -1.0, 0.0, pi * log(2), "Lorentzian left"),
        ("G2_026", "e^{-x^2}", "0", exp(-(X**2)), sympy.Integer(0), "-1", "0", -1.0, 0.0, pi * (1 - exp(-1)), "Gaussian left"),
        ("G2_027", "-x^3", "0", -(X**3), sympy.Integer(0), "-2", "-1", -2.0, -1.0, pi * sympy.Rational(62, 5), "Cubic left"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in shell_22:
        cases.append(_make_case(cid, "2.2_oy_shell_neg_x", fl, gl, fs, gs, al, bl, av, bv, "explicit", "x=0", "vertical", 0.0, "ok", "shell", ex, ["oy", "left_x"], note))

    # 2.3 Cross-check Shell (dx) vs Washer (dy) (10)
    cross_23: list[tuple[str, str, str, sympy.Expr, sympy.Expr, str, str, float, float, Callable[[float], float], Callable[[float], float], float, float, sympy.Expr | None, str]] = [
        ("G2_028", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, lambda y: math.sqrt(y), lambda y: y, 0.0, 1.0, pi * sympy.Rational(1, 6), "x vs x^2"),
        ("G2_029", r"\sqrt{x}", "x^2", sqrt(X), X**2, "0", "1", 0.0, 1.0, lambda y: math.sqrt(y), lambda y: y**2, 0.0, 1.0, pi * sympy.Rational(3, 10), "sqrt(x) vs x^2"),
        ("G2_030", "e^x", "1", exp(X), sympy.Integer(1), "0", "1", 0.0, 1.0, lambda y: 1.0, lambda y: math.log(y), 1.0, math.e, pi, "e^x vs 1"),
        ("G2_031", r"\ln(x)", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, lambda y: math.e, lambda y: math.exp(y), 0.0, 1.0, pi * (E**2 + 1) / 2, "ln(x) vs 0"),
        ("G2_032", "2x", "x^2", 2 * X, X**2, "0", "2", 0.0, 2.0, lambda y: math.sqrt(y), lambda y: y / 2.0, 0.0, 4.0, pi * sympy.Rational(8, 3), "2x vs x^2"),
        ("G2_033", r"\sqrt{x}", "x", sqrt(X), X, "0", "1", 0.0, 1.0, lambda y: y, lambda y: y**2, 0.0, 1.0, pi * sympy.Rational(2, 15), "sqrt(x) vs x"),
        ("G2_034", "x^3", "x", X**3, X, "0", "1", 0.0, 1.0, lambda y: y ** (1.0 / 3.0), lambda y: y, 0.0, 1.0, pi * sympy.Rational(4, 15), "x^3 vs x"),
        ("G2_035", "3x", "x^2", 3 * X, X**2, "0", "3", 0.0, 3.0, lambda y: math.sqrt(y), lambda y: y / 3.0, 0.0, 9.0, pi * sympy.Rational(27, 2), "3x vs x^2"),
        ("G2_036", "x^2 + 1", "5", X**2 + 1, sympy.Integer(5), "0", "2", 0.0, 2.0, lambda y: math.sqrt(y - 1.0), lambda y: 0.0, 1.0, 5.0, 8 * pi, "Paraboloid cup"),
        ("G2_037", r"\frac{1}{x}", "1", 1 / X, sympy.Integer(1), "1", "2", 1.0, 2.0, lambda y: 1.0 / y, lambda y: 1.0, 0.5, 1.0, None, "1/x vs 1? Wait [1,2] bounded by x=2"),
    ]
    # Note G2_037: between f=1/x and g=1 on [1, 2], at y in [0.5, 1], x goes from 1/y to 2! Let's fix outer_x_of_y for G2_037:
    # For x in [1, 2], 1/x <= 1, region is 1/x <= y <= 1, so for y in [0.5, 1], x goes from 1/y (left) to 2 (right)!
    cross_23[-1] = ("G2_037", r"\frac{1}{x}", "1", 1 / X, sympy.Integer(1), "1", "2", 1.0, 2.0, lambda y: 2.0, lambda y: 1.0 / y, 0.5, 1.0, pi * sympy.Rational(1, 3) if False else None, "1/x vs 1 on [1,2]")
    for cid, fl, gl, fs, gs, al, bl, av, bv, x_out, x_in, y0, y1, ex, note in cross_23:
        case = _make_case(cid, "2.3_oy_shell_vs_washer_dy", fl, gl, fs, gs, al, bl, av, bv, "explicit", "x=0", "vertical", 0.0, "ok", "shell", ex, ["oy", "cross_check"], note)
        v_dy = oracle_washer_dy(x_out, x_in, y0, y1, x_axis=0.0)
        assert is_numeric_match(case["expected_numeric"], v_dy), f"{cid}: Shell={case['expected_numeric']} != Washer_dy={v_dy}"
        cases.append(case)

    # 2.4 Both functions negative around Oy (8)
    shell_24 = [
        ("G2_038", "-x^2 - 1", "-x - 3", -(X**2) - 1, -X - 3, "0", "2", 0.0, 2.0, None, "Seed 2.4"),
        ("G2_039", "-1", "-3", sympy.Integer(-1), sympy.Integer(-3), "0", "2", 0.0, 2.0, 8 * pi, "Negative cylinder"),
        ("G2_040", "-x - 1", "-x - 4", -X - 1, -X - 4, "1", "3", 1.0, 3.0, 24 * pi, "Parallel negative lines"),
        ("G2_041", r"-\sqrt{x}", "-2", -sqrt(X), sympy.Integer(-2), "0", "4", 0.0, 4.0, None, "Negative sqrt"),
        ("G2_042", "-e^x", "-e^2", -exp(X), -(E**2), "0", "2", 0.0, 2.0, None, "Negative exp"),
        ("G2_043", r"-\cos(x) - 2", "-4", -cos(X) - 2, sympy.Integer(-4), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, None, "Negative cos"),
        ("G2_044", "-x^2 - 2", "-1", -(X**2) - 2, sympy.Integer(-1), "0", "1", 0.0, 1.0, None, "Negative quad vs -1"),
        ("G2_045", "-x^3 - 1", "-5", -(X**3) - 1, sympy.Integer(-5), "1", "2", 1.0, 2.0, None, "Negative cubic"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in shell_24:
        cases.append(_make_case(cid, "2.4_oy_both_negative", fl, gl, fs, gs, al, bl, av, bv, "explicit", "x=0", "vertical", 0.0, "ok", "shell", ex, ["oy", "negative_y"], note))

    # =========================================================================
    # GROUP 3: Parallel Shifted Axes (y=c, x=c, c != 0) — 45 cases
    # =========================================================================
    # 3.1 Horizontal axis below region (12)
    shift_31 = [
        ("G3_001", "x^2 + 3", "2", X**2 + 3, sympy.Integer(2), "0", "1", 0.0, 1.0, "y=1", 1.0, None, "Seed 3.1"),
        ("G3_002", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, "y=-1", -1.0, pi * sympy.Rational(7, 15), "x vs x^2 around y=-1"),
        ("G3_003", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, "y=-2", -2.0, pi * sympy.Rational(4, 5), "x vs x^2 around y=-2"),
        ("G3_004", r"\sin(x) + 2", "2", sin(X) + 2, sympy.Integer(2), "0", r"\pi", 0.0, math.pi, "y=1", 1.0, pi * (4 + pi / 2), "Shifted sine"),
        ("G3_005", r"\sqrt{x} + 1", "1", sqrt(X) + 1, sympy.Integer(1), "0", "4", 0.0, 4.0, "y=-1", -1.0, pi * sympy.Rational(88, 3), "Sqrt around y=-1"),
        ("G3_006", "e^x", "1", exp(X), sympy.Integer(1), "0", "1", 0.0, 1.0, "y=-1", -1.0, None, "Exp around y=-1"),
        ("G3_007", "4 - x^2", "0", 4 - X**2, sympy.Integer(0), "-2", "2", -2.0, 2.0, "y=-2", -2.0, None, "Parabola around y=-2"),
        ("G3_008", "5", "3", sympy.Integer(5), sympy.Integer(3), "0", "2", 0.0, 2.0, "y=1", 1.0, 24 * pi, "Hollow tube around y=1"),
        ("G3_009", "x + 3", "2", X + 3, sympy.Integer(2), "0", "2", 0.0, 2.0, "y=1", 1.0, None, "Triangle above y=1"),
        ("G3_010", r"\cosh(x)", "1", cosh(X), sympy.Integer(1), "-1", "1", -1.0, 1.0, "y=-1", -1.0, None, "Cosh around y=-1"),
        ("G3_011", r"\frac{1}{x} + 2", "2", 1 / X + 2, sympy.Integer(2), "1", "2", 1.0, 2.0, "y=1", 1.0, None, "1/x+2 around y=1"),
        ("G3_012", "x^2 + 2", "2", X**2 + 2, sympy.Integer(2), "0", "2", 0.0, 2.0, "y=0.5", 0.5, None, "Float c=0.5"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, ex, note in shift_31:
        cases.append(_make_case(cid, "3.1_horiz_below", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "horizontal", ac, "ok", "washer", ex, ["shifted", "horiz_below"], note))

    # 3.2 Horizontal axis above region (11)
    shift_32 = [
        ("G3_013", "x^2", "x", X**2, X, "0", "1", 0.0, 1.0, "y=2", 2.0, pi * sympy.Rational(8, 15), "Seed 3.2"),
        ("G3_014", "x^2", "0", X**2, sympy.Integer(0), "0", "1", 0.0, 1.0, "y=1", 1.0, pi * sympy.Rational(7, 15), "Disk complement around y=1"),
        ("G3_015", r"\sqrt{x}", "x^2", sqrt(X), X**2, "0", "1", 0.0, 1.0, "y=2", 2.0, pi * sympy.Rational(31, 30), "Sqrt vs x^2 around y=2"),
        ("G3_016", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, "y=2", 2.0, pi * (8 - pi / 2), "Sine around y=2"),
        ("G3_017", "e^x", "x + 2", exp(X), X + 2, "0", "1", 0.0, 1.0, "y=4", 4.0, None, "Exp below y=4"),
        ("G3_018", "1", "0", sympy.Integer(1), sympy.Integer(0), "0", "3", 0.0, 3.0, "y=3", 3.0, 15 * pi, "Rect below y=3"),
        ("G3_019", "-x^2", "-1", -(X**2), sympy.Integer(-1), "-1", "1", -1.0, 1.0, "y=1", 1.0, None, "Neg region below y=1"),
        ("G3_020", r"\ln(x)", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, "y=2", 2.0, None, "Ln below y=2"),
        ("G3_021", r"\cos(x)", "0", cos(X), sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, "y=3", 3.0, None, "Cos below y=3"),
        ("G3_022", "x^3", "x^2", X**3, X**2, "0", "1", 0.0, 1.0, "y=2", 2.0, None, "Cubic vs quad below y=2"),
        ("G3_023", r"\frac{1}{1+x^2}", "0", 1 / (1 + X**2), sympy.Integer(0), "-1", "1", -1.0, 1.0, "y=2", 2.0, None, "Lorentzian below y=2"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, ex, note in shift_32:
        cases.append(_make_case(cid, "3.2_horiz_above", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "horizontal", ac, "ok", "washer", ex, ["shifted", "horiz_above"], note))

    # 3.3 Vertical axis left of region (c < a) (11)
    shift_33 = [
        ("G3_024", r"\sqrt{x}", "x^2", sqrt(X), X**2, "0", "1", 0.0, 1.0, "x=-1", -1.0, pi * sympy.Rational(29, 30), "Seed 3.3"),
        ("G3_025", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, "x=-1", -1.0, pi * sympy.Rational(1, 2), "x vs x^2 around x=-1"),
        ("G3_026", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, "x=-2", -2.0, pi * sympy.Rational(5, 6), "x vs x^2 around x=-2"),
        ("G3_027", "4 - x^2", "0", 4 - X**2, sympy.Integer(0), "0", "2", 0.0, 2.0, "x=-1", -1.0, pi * sympy.Rational(56, 3), "Parabola around x=-1"),
        ("G3_028", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, "x=-1", -1.0, 2 * pi * (pi + 2), "Sine around x=-1"),
        ("G3_029", "e^x", "1", exp(X), sympy.Integer(1), "0", "1", 0.0, 1.0, "x=-2", -2.0, None, "Exp around x=-2"),
        ("G3_030", r"\ln(x)", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, "x=0.5", 0.5, None, "Ln around x=0.5"),
        ("G3_031", "3", "1", sympy.Integer(3), sympy.Integer(1), "1", "3", 1.0, 3.0, "x=-1", -1.0, 24 * pi, "Rect around x=-1"),
        ("G3_032", r"\sqrt{x}", "0", sqrt(X), sympy.Integer(0), "0", "4", 0.0, 4.0, "x=-1", -1.0, None, "Sqrt around x=-1"),
        ("G3_033", r"\frac{1}{x}", "0", 1 / X, sympy.Integer(0), "1", "3", 1.0, 3.0, "x=-1", -1.0, None, "1/x around x=-1"),
        ("G3_034", "x^2", "0", X**2, sympy.Integer(0), "1", "2", 1.0, 2.0, "x=0.5", 0.5, None, "Parabola around x=0.5"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, ex, note in shift_33:
        cases.append(_make_case(cid, "3.3_vert_left", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "vertical", ac, "ok", "shell", ex, ["shifted", "vert_left"], note))

    # 3.4 Vertical axis right of region (c > b) (11)
    shift_34 = [
        ("G3_035", r"\sqrt{x}", "x^2", sqrt(X), X**2, "0", "1", 0.0, 1.0, "x=2", 2.0, pi * sympy.Rational(31, 30), "Seed 3.4"),
        ("G3_036", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, "x=1", 1.0, pi * sympy.Rational(1, 6), "x vs x^2 around x=1"),
        ("G3_037", "x", "x^2", X, X**2, "0", "1", 0.0, 1.0, "x=2", 2.0, pi * sympy.Rational(1, 2), "x vs x^2 around x=2"),
        ("G3_038", "x^2", "4", X**2, sympy.Integer(4), "0", "2", 0.0, 2.0, "x=3", 3.0, 24 * pi, "Quad vs 4 around x=3"),
        ("G3_039", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, "x=4", 4.0, 2 * pi * (8 - pi), "Sine around x=4"),
        ("G3_040", "e^{-x}", "0", exp(-X), sympy.Integer(0), "0", "1", 0.0, 1.0, "x=2", 2.0, None, "Exp around x=2"),
        ("G3_041", r"\ln(x)", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, "x=3", 3.0, None, "Ln around x=3"),
        ("G3_042", "3", "1", sympy.Integer(3), sympy.Integer(1), "0", "2", 0.0, 2.0, "x=5", 5.0, 32 * pi, "Rect around x=5"),
        ("G3_043", "1 - x^2", "0", 1 - X**2, sympy.Integer(0), "-1", "1", -1.0, 1.0, "x=2", 2.0, None, "Arch around x=2"),
        ("G3_044", r"\cos(x)", "0", cos(X), sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, "x=2", 2.0, None, "Cos around x=2"),
        ("G3_045", r"\frac{1}{1+x^2}", "0", 1 / (1 + X**2), sympy.Integer(0), "0", "1", 0.0, 1.0, "x=3", 3.0, None, "Lorentzian around x=3"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, ex, note in shift_34:
        cases.append(_make_case(cid, "3.4_vert_right", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "vertical", ac, "ok", "shell", ex, ["shifted", "vert_right"], note))

    # =========================================================================
    # GROUP 4: Intersections, Sub-Interval Splitting & Auto-Detect — 50 cases
    # =========================================================================
    # 4.1 Explicit bounds with 1 interior crossing (incl. signed-zero traps) (12)
    cross_41 = [
        ("G4_001", r"\sin(x)", r"\cos(x)", sin(X), cos(X), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, "y=0", "horizontal", 0.0, "Signed-zero trap sin vs cos"),
        ("G4_002", "e^x", "e^{-x}", exp(X), exp(-X), "-1", "1", -1.0, 1.0, "y=0", "horizontal", 0.0, "Signed-zero trap exp vs exp(-x)"),
        ("G4_003", "x", "1", X, sympy.Integer(1), "0", "2", 0.0, 2.0, "y=0", "horizontal", 0.0, "Signed-zero trap x vs 1"),
        ("G4_004", "x^2", "1", X**2, sympy.Integer(1), "0", "2", 0.0, 2.0, "y=0", "horizontal", 0.0, "x^2 vs 1 crossing at 1"),
        ("G4_005", r"\sqrt{x}", "1", sqrt(X), sympy.Integer(1), "0", "4", 0.0, 4.0, "y=0", "horizontal", 0.0, "sqrt(x) vs 1 crossing at 1"),
        ("G4_006", "x^3 + 2", "x + 2", X**3 + 2, X + 2, "-1", "1", -1.0, 1.0, "y=0", "horizontal", 0.0, "Crossing at 0"),
        ("G4_007", r"\sin(x)", "x", sin(X), X, "-1", "1", -1.0, 1.0, "x=1", "vertical", 1.0, "Shell crossing at 0"),
        ("G4_008", r"\ln(x)", r"\frac{1}{x}", log(X), 1 / X, "1", "3", 1.0, 3.0, "y=0", "horizontal", 0.0, "Transcendental crossing"),
        ("G4_009", r"\arccos(x)", r"\arcsin(x)", acos(X), asin(X), "0", "1", 0.0, 1.0, "y=0", "horizontal", 0.0, "Inverse trig crossing"),
        ("G4_010", "2x", "x^2", 2 * X, X**2, "1", "3", 1.0, 3.0, "y=0", "horizontal", 0.0, "Crossing at 2"),
        ("G4_011", r"\tan(x)", "1", tan(X), sympy.Integer(1), "0", r"\frac{\pi}{3}", 0.0, math.pi / 3, "y=0", "horizontal", 0.0, "tan(x) vs 1 crossing at pi/4"),
        ("G4_012", "x^2 + 1", "2x + 1", X**2 + 1, 2 * X + 1, "1", "3", 1.0, 3.0, "y=0", "horizontal", 0.0, "Crossing at 2"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, atype, ac, note in cross_41:
        meth = "shell" if atype == "vertical" else "washer"
        cases.append(_make_case(cid, "4.1_explicit_1_crossing", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, atype, ac, "ok", meth, None, ["splitting", "1_crossing"], note, timeout_sec=10.0))

    # 4.2 Explicit bounds with 2–4 interior crossings (11)
    cross_42 = [
        ("G4_013", r"\sin(2x) + 2", r"\cos(2x) + 2", sin(2 * X) + 2, cos(2 * X) + 2, "0", r"\pi", 0.0, math.pi, "y=0", "horizontal", 0.0, "Seed 4.2 trig 2 crossings"),
        ("G4_014", "x^3 - 3x + 4", "4", X**3 - 3 * X + 4, sympy.Integer(4), "-2", "2", -2.0, 2.0, "y=0", "horizontal", 0.0, "Seed 4.2 cubic 3 crossings"),
        ("G4_015", r"\sin(3x) + 2", "2", sin(3 * X) + 2, sympy.Integer(2), "0", r"\pi", 0.0, math.pi, "y=0", "horizontal", 0.0, "sin(3x)+2 vs 2"),
        ("G4_016", "x^3 + 1", "x + 1", X**3 + 1, X + 1, "-1", "1", -1.0, 1.0, "y=0", "horizontal", 0.0, "Crossing at 0 inside [-1,1]"),
        ("G4_017", "x^4 - 5x^2 + 6", "2", X**4 - 5 * X**2 + 6, sympy.Integer(2), "-2.5", "2.5", -2.5, 2.5, "y=0", "horizontal", 0.0, "4 crossings"),
        ("G4_018", r"\cos(2x) + 3", "3", cos(2 * X) + 3, sympy.Integer(3), "0", r"\pi", 0.0, math.pi, "y=0", "horizontal", 0.0, "2 crossings"),
        ("G4_019", "x^3 - x + 2", "2", X**3 - X + 2, sympy.Integer(2), "-2", "2", -2.0, 2.0, "x=3", "vertical", 3.0, "Shell 3 crossings"),
        ("G4_020", "|x| + 1", "2", Abs(X) + 1, sympy.Integer(2), "-2", "2", -2.0, 2.0, "y=0", "horizontal", 0.0, "Abs 2 crossings"),
        ("G4_021", "x^2 + 1", "3x - 1", X**2 + 1, 3 * X - 1, "0", "3", 0.0, 3.0, "y=0", "horizontal", 0.0, "2 crossings at 1, 2"),
        ("G4_022", r"\sin(2x) + 3", r"\frac{7}{2}", sin(2 * X) + 3, sympy.Rational(7, 2), "0", r"\pi", 0.0, math.pi, "y=0", "horizontal", 0.0, "2 crossings at pi/12, 5pi/12"),
        ("G4_023", "x^4 + 1", "x^2 + 1", X**4 + 1, X**2 + 1, "-1.5", "1.5", -1.5, 1.5, "y=0", "horizontal", 0.0, "3 crossings -1,0,1"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, atype, ac, note in cross_42:
        meth = "shell" if atype == "vertical" else "washer"
        cases.append(_make_case(cid, "4.2_explicit_multi_crossing", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, atype, ac, "ok", meth, None, ["splitting", "multi_crossing"], note, timeout_sec=10.0))

    # 4.3 Auto-detect bounds: 2 intersections (14)
    auto_43 = [
        ("G4_024", "4 - x^2", "x + 2", 4 - X**2, X + 2, "y=0", "horizontal", 0.0, None, "Seed 4.3 [-2, 1]"),
        ("G4_025", "x", "x^2", X, X**2, "y=0", "horizontal", 0.0, pi * sympy.Rational(2, 15), "Auto [0, 1]"),
        ("G4_026", r"\sqrt{x}", "x^2", sqrt(X), X**2, "y=0", "horizontal", 0.0, pi * sympy.Rational(3, 10), "Auto [0, 1] domain boundary"),
        ("G4_027", "2 - x^2", "0", 2 - X**2, sympy.Integer(0), "y=0", "horizontal", 0.0, None, "Irrational roots +-sqrt(2)"),
        ("G4_028", "x^2 + 1", "5", X**2 + 1, sympy.Integer(5), "y=0", "horizontal", 0.0, None, "Auto [-2, 2]"),
        ("G4_029", "e^x", "2x + 1", exp(X), 2 * X + 1, "y=0", "horizontal", 0.0, None, "Transcendental auto roots"),
        ("G4_030", r"\ln(x)", "x - 2", log(X), X - 2, "y=0", "horizontal", 0.0, None, "Transcendental ln auto"),
        ("G4_031", r"\cosh(x)", "2", cosh(X), sympy.Integer(2), "y=0", "horizontal", 0.0, None, "Hyperbolic auto"),
        ("G4_032", r"\frac{x^2}{x^2+1}", r"\frac{1}{2}", X**2 / (X**2 + 1), sympy.Rational(1, 2), "y=0", "horizontal", 0.0, None, "Rational auto [-1, 1]"),
        ("G4_033", "|x|", "2", Abs(X), sympy.Integer(2), "y=0", "horizontal", 0.0, pi * sympy.Rational(32, 3), "Abs auto [-2, 2]"),
        ("G4_034", "4x - x^2", "x", 4 * X - X**2, X, "x=0", "vertical", 0.0, None, "Shell auto [0, 3]"),
        ("G4_035", "x^2", "4x - 3", X**2, 4 * X - 3, "y=0", "horizontal", 0.0, None, "Auto [1, 3]"),
        ("G4_036", r"\sqrt{4 - x^2}", "1", sqrt(4 - X**2), sympy.Integer(1), "y=0", "horizontal", 0.0, 4 * sqrt(3) * pi, "Napkin ring auto"),
        ("G4_037", "e^{-x}", "1 - x", exp(-X), 1 - X, "y=0", "horizontal", 0.0, None, "e^-x vs 1-x wait: single root at 0! Change to 1/2 + x/2 -> Wait check!"),
    ]
    # Replace G4_037 with a verified 2-root transcendental equation: e^{-x} = 0.8 - 0.3x? No, e^{-x} = 2 - x^2!
    # Check e^{-x} vs 2 - x^2: at x=-1, e^1=2.71 > 1; at x=0, 1 < 2; at x=2, e^-2=0.135 > -2 -> 2 roots!
    auto_43[-1] = ("G4_037", "e^{-x}", "2 - x^2", exp(-X), 2 - X**2, "y=0", "horizontal", 0.0, None, "Transcendental e^-x vs 2-x^2")
    for cid, fl, gl, fs, gs, ax, atype, ac, ex, note in auto_43:
        meth = "shell" if atype == "vertical" else "washer"
        cases.append(_make_case(cid, "4.3_auto_2_roots", fl, gl, fs, gs, None, None, None, None, "auto", ax, atype, ac, "ok", meth, ex, ["auto", "2_roots"], note, timeout_sec=10.0))

    # 4.4 Auto-detect bounds: >= 3 intersections (8)
    auto_44 = [
        ("G4_038", "x^3 + 3", "x + 3", X**3 + 3, X + 3, "y=0", "horizontal", 0.0, None, "Seed 4.4 roots -1,0,1"),
        ("G4_039", "x^3", "x", X**3, X, "y=0", "horizontal", 0.0, pi * sympy.Rational(8, 21), "Symmetric cubic roots -1,0,1"),
        ("G4_040", "x^4", "x^2", X**4, X**2, "y=0", "horizontal", 0.0, pi * sympy.Rational(8, 45), "Quartic roots -1,0,1"),
        ("G4_041", r"\sin(x)", r"\frac{x}{2}", sin(X), X / 2, "y=0", "horizontal", 0.0, None, "3 transcendental roots"),
        ("G4_042", r"\tanh(x)", r"\frac{x}{2}", tanh(X), X / 2, "y=0", "horizontal", 0.0, None, "3 tanh roots"),
        ("G4_043", "x^3 - 4x + 5", "5", X**3 - 4 * X + 5, sympy.Integer(5), "y=0", "horizontal", 0.0, None, "Roots -2,0,2"),
        ("G4_044", "x^4 - 5x^2 + 6", "2", X**4 - 5 * X**2 + 6, sympy.Integer(2), "y=0", "horizontal", 0.0, None, "4 roots +-1, +-2"),
        ("G4_045", "x^3 + 4", "4x + 4", X**3 + 4, 4 * X + 4, "x=3", "vertical", 3.0, None, "Shell 3 roots -2,0,2"),
    ]
    for cid, fl, gl, fs, gs, ax, atype, ac, ex, note in auto_44:
        meth = "shell" if atype == "vertical" else "washer"
        cases.append(_make_case(cid, "4.4_auto_3plus_roots", fl, gl, fs, gs, None, None, None, None, "auto", ax, atype, ac, "ok", meth, ex, ["auto", "multi_region"], note, timeout_sec=10.0))

    # 4.5 Tangent / even-multiplicity roots inside explicit bounds (5)
    tang_45 = [
        ("G4_046", "(x - 1)^2 + 1", "1", (X - 1) ** 2 + 1, sympy.Integer(1), "0", "2", 0.0, 2.0, pi * sympy.Rational(26, 15), "Seed 4.5 tangent at x=1"),
        ("G4_047", "x^2 + 2", "2", X**2 + 2, sympy.Integer(2), "-1", "1", -1.0, 1.0, pi * sympy.Rational(46, 15), "Tangent at x=0"),
        ("G4_048", "x^2 + 1", "2x", X**2 + 1, 2 * X, "0", "2", 0.0, 2.0, None, "Parabola tangent to 2x at x=1"),
        ("G4_049", r"\cos(x) + 1", "2", cos(X) + 1, sympy.Integer(2), r"-\frac{\pi}{2}", r"\frac{\pi}{2}", -math.pi / 2, math.pi / 2, None, "Cos tangent at x=0"),
        ("G4_050", "(x - 1)^4 + 1", "1", (X - 1) ** 4 + 1, sympy.Integer(1), "0", "2", 0.0, 2.0, None, "Multiplicity-4 touch at x=1"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in tang_45:
        cases.append(_make_case(cid, "4.5_tangent_even_root", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", "washer", ex, ["tangent"], note, timeout_sec=10.0))

    # =========================================================================
    # GROUP 5: Self-Intersection & Degenerate Edge Cases — 30 cases
    # =========================================================================
    # 5.1 Full horizontal axis crossing f > c > g on [a, b] (12)
    self_51 = [
        ("G5_001", "2", "-1", sympy.Integer(2), sympy.Integer(-1), "0", "3", 0.0, 3.0, "y=0", 0.0, 12 * pi, "Seed 5.1 constant union 12*pi"),
        ("G5_002", "1", "-2", sympy.Integer(1), sympy.Integer(-2), "0", "2", 0.0, 2.0, "y=0", 0.0, 8 * pi, "Constant flipped dominance"),
        ("G5_003", "1", "-1", sympy.Integer(1), sympy.Integer(-1), "0", "2", 0.0, 2.0, "y=0", 0.0, 2 * pi, "Equal radii"),
        ("G5_004", "x + 2", "-1", X + 2, sympy.Integer(-1), "0", "2", 0.0, 2.0, "y=0", 0.0, None, "Linear vs -1"),
        ("G5_005", "x + 1", "-x - 1", X + 1, -X - 1, "0", "2", 0.0, 2.0, "y=0", 0.0, None, "Symmetric crossing"),
        ("G5_006", "x^2 + 1", "-2", X**2 + 1, sympy.Integer(-2), "0", "2", 0.0, 2.0, "y=0", 0.0, None, "Equal-radius switch inside"),
        ("G5_007", "3", "0", sympy.Integer(3), sympy.Integer(0), "0", "2", 0.0, 2.0, "y=1", 1.0, 8 * pi, "Shifted axis y=1 crossing"),
        ("G5_008", "2", "-3", sympy.Integer(2), sympy.Integer(-3), "0", "1", 0.0, 1.0, "y=-1", -1.0, 9 * pi, "Shifted axis y=-1 crossing"),
        ("G5_009", r"\sin(x) + 1", "-1", sin(X) + 1, sympy.Integer(-1), "0", r"\pi", 0.0, math.pi, "y=0", 0.0, None, "Trig crossing"),
        ("G5_010", "e^x", "-1", exp(X), sympy.Integer(-1), "0", "1", 0.0, 1.0, "y=0", 0.0, None, "Exp crossing"),
        ("G5_011", r"\ln(x)", "-1", log(X), sympy.Integer(-1), "e^{-1}", "e", math.exp(-1), math.e, "y=0", 0.0, None, "Ln crossing"),
        ("G5_012", "1 - x^2", "x^2 - 1", 1 - X**2, X**2 - 1, "-1", "1", -1.0, 1.0, "y=0", 0.0, pi * sympy.Rational(16, 15), "Symmetric lens"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, ex, note in self_51:
        cases.append(_make_case(cid, "5.1_self_intersect_full", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "horizontal", ac, "warning_self_intersect", "envelope", ex, ["self_intersect", "full"], note))

    # 5.2 Partial horizontal axis crossing (8)
    self_52 = [
        ("G5_013", "x + 1", "x - 1", X + 1, X - 1, "0", "2", 0.0, 2.0, "y=0", 0.0, None, "Seed 5.2 switch at x=1"),
        ("G5_014", "x", "-1", X, sympy.Integer(-1), "0", "2", 0.0, 2.0, "y=0", 0.0, pi * sympy.Rational(10, 3), "x vs -1 switch at x=1"),
        ("G5_015", r"\sin(x)", "-0.5", sin(X), sympy.Rational(-1, 2), "0", r"\pi", 0.0, math.pi, "y=0", 0.0, None, "Sin vs -0.5"),
        ("G5_016", r"\sin(x)", r"\cos(x)", sin(X), cos(X), "0", r"\pi", 0.0, math.pi, "y=0", 0.0, None, "Crosses x-axis at pi/2"),
        ("G5_017", "2x", "x - 1", 2 * X, X - 1, "0", "2", 0.0, 2.0, "y=0", 0.0, None, "Partial below axis"),
        ("G5_018", "x^2 + 1", "x - 1", X**2 + 1, X - 1, "0", "2", 0.0, 2.0, "y=0", 0.0, None, "g crosses axis at x=1"),
        ("G5_019", "x", "-1", X, sympy.Integer(-1), "-1", "2", -1.0, 2.0, "y=0", 0.0, None, "f crosses axis at x=0"),
        ("G5_020", "x^2", "-1", X**2, sympy.Integer(-1), "-1", "1", -1.0, 1.0, "y=0", 0.0, 2 * pi, "g=-1 dominates everywhere on [-1,1]"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, ex, note in self_52:
        cases.append(_make_case(cid, "5.2_self_intersect_partial", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "horizontal", ac, "warning_self_intersect", "envelope", ex, ["self_intersect", "partial"], note))

    # 5.3 Vertical axis x=c strictly inside (a, b) (6)
    self_53 = [
        ("G5_021", "4 - x^2", "0", 4 - X**2, sympy.Integer(0), "-1", "2", -1.0, 2.0, "x=0", 0.0, "Seed 5.3 vertical overlap"),
        ("G5_022", "1 - x^2", "0", 1 - X**2, sympy.Integer(0), "-1", "1", -1.0, 1.0, "x=0", 0.0, "Symmetric vertical crossing"),
        ("G5_023", "x + 2", "0", X + 2, sympy.Integer(0), "-1", "1", -1.0, 1.0, "x=0", 0.0, "Linear vertical crossing"),
        ("G5_024", "3", "1", sympy.Integer(3), sympy.Integer(1), "-1", "2", -1.0, 2.0, "x=0", 0.0, "Constant vertical crossing"),
        ("G5_025", r"\cos(x)", "0", cos(X), sympy.Integer(0), r"-\frac{\pi}{4}", r"\frac{\pi}{2}", -math.pi / 4, math.pi / 2, "x=0", 0.0, "Cos vertical crossing"),
        ("G5_026", "4 - (x-1)^2", "0", 4 - (X - 1) ** 2, sympy.Integer(0), "0", "3", 0.0, 3.0, "x=1", 1.0, "Shifted x=1 vertical crossing"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, ac, note in self_53:
        cases.append(_make_case(cid, "5.3_self_intersect_vertical", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, "vertical", ac, "warning_self_intersect", "shell", None, ["self_intersect", "vertical"], note))

    # 5.4 Degenerate regions (4)
    cases.append(_make_case("G5_027", "5.4_degenerate", r"\sin^2(x) + \cos^2(x)", "1", sin(X) ** 2 + cos(X) ** 2, sympy.Integer(1), "0", "2", 0.0, 2.0, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", sympy.Integer(0), ["degenerate", "identical_explicit"], "f == g explicitly should give V=0"))
    cases.append(_make_case("G5_028", "5.4_degenerate", "x", "0", X, sympy.Integer(0), "1", "1", 1.0, 1.0, "explicit", "y=0", "horizontal", 0.0, "error", "none", None, ["degenerate", "zero_width"], "a == b rejected by BoundResolutionError"))
    cases.append(_make_case("G5_029", "5.4_degenerate", "x", "0", X, sympy.Integer(0), "2", "0", 2.0, 0.0, "explicit", "y=0", "horizontal", 0.0, "error", "none", None, ["degenerate", "reversed_bounds"], "a > b rejected by BoundResolutionError"))
    cases.append(_make_case("G5_030", "5.4_degenerate", "0", "0", sympy.Integer(0), sympy.Integer(0), "0", "2", 0.0, 2.0, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", sympy.Integer(0), ["degenerate", "zero_zero"], "f=0, g=0 explicitly should give V=0"))

    # =========================================================================
    # GROUP 6: Oblique Axes & Pappus (20 cases — expected_status="unsupported")
    # =========================================================================
    oblique_specs = [
        ("G6_001", r"\sqrt{x}", "x", sqrt(X), X, "0", "1", 0.0, 1.0, "y=x", 1.0, -1.0, 0.0, "Seed 6.1"),
        ("G6_002", "x^2", "0", X**2, sympy.Integer(0), "0", "1", 0.0, 1.0, "y=x", 1.0, -1.0, 0.0, "Parabola around y=x"),
        ("G6_003", "2", "1", sympy.Integer(2), sympy.Integer(1), "0", "1", 0.0, 1.0, "y=-x", 1.0, 1.0, 0.0, "Rect around y=-x"),
        ("G6_004", "x^2 + 1", "1", X**2 + 1, sympy.Integer(1), "0", "2", 0.0, 2.0, "y=2x-5", 2.0, -1.0, -5.0, "Quad around y=2x-5"),
        ("G6_005", r"\sqrt{x}", "0", sqrt(X), sympy.Integer(0), "0", "4", 0.0, 4.0, "x+y=10", 1.0, 1.0, -10.0, "Sqrt around x+y=10"),
        ("G6_006", "e^x", "1", exp(X), sympy.Integer(1), "0", "1", 0.0, 1.0, "y=-x", 1.0, 1.0, 0.0, "Exp around y=-x"),
        ("G6_007", r"\sin(x) + 3", "3", sin(X) + 3, sympy.Integer(3), "0", r"\pi", 0.0, math.pi, "y=x", 1.0, -1.0, 0.0, "Sine around y=x"),
        ("G6_008", "x^3", "x^2", X**3, X**2, "0", "1", 0.0, 1.0, "y=x+1", 1.0, -1.0, 1.0, "Cubic vs quad around y=x+1"),
        ("G6_009", "4", "2", sympy.Integer(4), sympy.Integer(2), "1", "3", 1.0, 3.0, "y=-x+1", 1.0, 1.0, -1.0, "Square around y=-x+1"),
        ("G6_010", r"\ln(x)", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, "y=x+2", 1.0, -1.0, 2.0, "Ln around y=x+2"),
        ("G6_011", r"\frac{1}{x}", "0", 1 / X, sympy.Integer(0), "1", "2", 1.0, 2.0, "y=-2x", 2.0, 1.0, 0.0, "1/x around y=-2x"),
        ("G6_012", "x^2 + 2", "x + 2", X**2 + 2, X + 2, "0", "1", 0.0, 1.0, "y=3x-4", 3.0, -1.0, -4.0, "Quad vs linear around y=3x-4"),
        # 6.2 Geometric symmetry / cone check (5)
        ("G6_013", "1", "x", sympy.Integer(1), X, "0", "1", 0.0, 1.0, "y=1-x", 1.0, 1.0, -1.0, "Right triangle around hypotenuse"),
        ("G6_014", "2", "0", sympy.Integer(2), sympy.Integer(0), "0", "2", 0.0, 2.0, "y=x+4", 1.0, -1.0, 4.0, "Square symmetry"),
        ("G6_015", "x", "0", X, sympy.Integer(0), "0", "1", 0.0, 1.0, "y=2x+1", 2.0, -1.0, 1.0, "Triangle cone symmetry"),
        ("G6_016", "3 - x", "0", 3 - X, sympy.Integer(0), "0", "3", 0.0, 3.0, "y=-x-1", 1.0, 1.0, 1.0, "Triangle offset"),
        ("G6_017", "2 - x", "x", 2 - X, X, "0", "1", 0.0, 1.0, "y=x+2", 1.0, -1.0, 2.0, "Triangle around y=x+2"),
        # 6.3 Oblique crossing (3)
        ("G6_018", "4 - x^2", "0", 4 - X**2, sympy.Integer(0), "-2", "2", -2.0, 2.0, "y=x", 1.0, -1.0, 0.0, "Oblique axis cuts region"),
        ("G6_019", "x + 1", "0", X + 1, sympy.Integer(0), "0", "2", 0.0, 2.0, "y=2x", 2.0, -1.0, 0.0, "Oblique axis cuts region"),
        ("G6_020", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, "y=0.5x", 0.5, -1.0, 0.0, "Oblique axis cuts sine"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, A, B, C, note in oblique_specs:
        pappus_ref = oracle_pappus_oblique(fs, gs, av, bv, A, B, C)
        c = _make_case(cid, "6_oblique_pappus", fl, gl, None, None, al, bl, av, bv, "explicit", ax, "oblique", 0.0, "unsupported", "pappus", None, ["oblique", "unsupported"], f"{note} (Pappus ref={pappus_ref:.6f})")
        c["expected_numeric"] = pappus_ref
        cases.append(c)

    # =========================================================================
    # GROUP 7: Improper Integrals, Singularities & Non-Elementary — 25 cases
    # =========================================================================
    # 7.1 Infinite convergent (8, unsupported by design)
    imp_71 = [
        ("G7_001", "e^{-x}", "0", "0", r"\infty", "y=0", pi / 2, "Seed 7.1 exp(-x)"),
        ("G7_002", r"\frac{1}{x}", "0", "1", r"\infty", "y=0", pi, "Seed 7.1 Gabriel's Horn"),
        ("G7_003", "e^{-x}", "0", "0", r"\infty", "x=0", 2 * pi, "Seed 7.1 infinite shell"),
        ("G7_004", "e^{-2x}", "0", "0", r"\infty", "y=0", pi / 4, "exp(-2x) [0, inf)"),
        ("G7_005", r"\frac{1}{x^2}", "0", "1", r"\infty", "y=0", pi / 3, "1/x^2 [1, inf)"),
        ("G7_006", r"\frac{1}{x^2 + 1}", "0", "0", r"\infty", "y=0", pi**2 / 4, "Lorentzian [0, inf)"),
        ("G7_007", "e^{x}", "0", r"-\infty", "0", "y=0", pi / 2, "(-inf, 0]"),
        ("G7_008", "x e^{-x}", "0", "0", r"\infty", "x=0", 4 * pi, "Shell [0, inf)"),
    ]
    for cid, fl, gl, al, bl, ax, ex, note in imp_71:
        cases.append(_make_case(cid, "7.1_improper_convergent", fl, gl, None, None, al, bl, None, None, "explicit", ax, "horizontal", 0.0, "unsupported", "none", ex, ["improper", "infinite_bound", "unsupported"], note, timeout_sec=10.0))

    # 7.2 Infinite divergent (4, unsupported by design)
    imp_72 = [
        ("G7_009", r"\frac{1}{\sqrt{x}}", "0", "1", r"\infty", "y=0", "Seed 7.2 divergent"),
        ("G7_010", r"\frac{1}{x^{1/3}}", "0", "1", r"\infty", "y=0", "Divergent x^-1/3"),
        ("G7_011", "1", "0", "0", r"\infty", "y=0", "Divergent constant"),
        ("G7_012", r"\frac{1}{x}", "0", "1", r"\infty", "x=0", "Divergent shell 1/x"),
    ]
    for cid, fl, gl, al, bl, ax, note in imp_72:
        cases.append(_make_case(cid, "7.2_improper_divergent", fl, gl, None, None, al, bl, None, None, "explicit", ax, "horizontal", 0.0, "unsupported", "none", None, ["improper", "divergent", "unsupported"], note, timeout_sec=10.0))

    # 7.3 Integrable endpoint singularities (5)
    sing_73 = [
        ("G7_013", "x^{-1/4}", "0", X ** sympy.Rational(-1, 4), sympy.Integer(0), "0", "1", 0.0, 1.0, 2 * pi, "Seed 7.3 integrable pole at 0"),
        ("G7_014", "x^{-1/3}", "0", X ** sympy.Rational(-1, 3), sympy.Integer(0), "0", "1", 0.0, 1.0, 3 * pi, "Integrable x^-1/3 at 0"),
        ("G7_015", r"\ln(x)", "0", log(X), sympy.Integer(0), "0", "1", 0.0, 1.0, 2 * pi, "Log singularity at x=0"),
        ("G7_016", "(1 - x)^{-1/4}", "0", (1 - X) ** sympy.Rational(-1, 4), sympy.Integer(0), "0", "1", 0.0, 1.0, 2 * pi, "Singularity at x=1"),
        ("G7_017", r"x^{-1/2}", "0", X ** sympy.Rational(-1, 2), sympy.Integer(0), "0", "1", 0.0, 1.0, None, "x^-1/2 squared is 1/x -> DIVERGES!"),
    ]
    # Note G7_017: (x^-1/2)^2 = 1/x diverges! Let's replace G7_017 with x^{-1/2} around x=0 (Shell: 2*pi*int_0^1 x * x^-1/2 dx = 4*pi/3)!
    sing_73[-1] = ("G7_017", "x^{-1/2}", "0", X ** sympy.Rational(-1, 2), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(4, 3), "Shell of x^-1/2 on [0,1]")
    for idx_s, (cid, fl, gl, fs, gs, al, bl, av, bv, ex, note) in enumerate(sing_73):
        ax = "x=0" if idx_s == 4 else "y=0"
        atype = "vertical" if idx_s == 4 else "horizontal"
        meth = "shell" if idx_s == 4 else "disk"
        cases.append(_make_case(cid, "7.3_integrable_singularity", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, atype, 0.0, "ok", meth, ex, ["singularity", "integrable"], note, timeout_sec=10.0))

    # 7.4 Non-elementary antiderivatives (8)
    nonelem_74 = [
        ("G7_018", "e^{-x^2}", "0", exp(-(X**2)), sympy.Integer(0), "0", "1", 0.0, 1.0, "Seed 7.4 Gaussian"),
        ("G7_019", r"\frac{\sin(x)}{x}", "0", sin(X) / X, sympy.Integer(0), r"\frac{\pi}{6}", r"\frac{\pi}{2}", math.pi / 6, math.pi / 2, "Seed 7.4 sinc"),
        ("G7_020", r"\sqrt{1 + x^3}", "1", sqrt(1 + X**3), sympy.Integer(1), "0", "1", 0.0, 1.0, "Seed 7.4 elliptic"),
        ("G7_021", r"\sin(x^2)", "0", sin(X**2), sympy.Integer(0), "0", r"\sqrt{\pi}", 0.0, math.sqrt(math.pi), "Fresnel sin(x^2)"),
        ("G7_022", "x^x", "0", X**X, sympy.Integer(0), "1", "2", 1.0, 2.0, "x^x [1, 2]"),
        ("G7_023", r"e^{x^2}", "1", exp(X**2), sympy.Integer(1), "0", "1", 0.0, 1.0, "Dawson exp(x^2)"),
        ("G7_024", r"\cos(e^x)", "0", cos(exp(X)), sympy.Integer(0), "0", "1", 0.0, 1.0, "cos(e^x)"),
        ("G7_025", r"\frac{e^x}{x}", "0", exp(X) / X, sympy.Integer(0), "1", "2", 1.0, 2.0, "Ei integral exp(x)/x"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, note in nonelem_74:
        cases.append(_make_case(cid, "7.4_non_elementary", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", None, ["non_elementary", "numeric_fallback"], note, timeout_sec=10.0))

    # =========================================================================
    # GROUP 8: LaTeX Parser Stress-Test (30 cases)
    # =========================================================================
    # 8.1 Implicit multiplication & spacing (8)
    par_81 = [
        ("G8_001", "2x", "0", 2 * X, sympy.Integer(0), "0", "2", 0.0, 2.0, pi * sympy.Rational(32, 3), "2x"),
        ("G8_002", "3x^2", "0", 3 * X**2, sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(9, 5), "3x^2"),
        ("G8_003", r"x\sin(x)", "0", X * sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, None, "x\\sin(x)"),
        ("G8_004", r"x e^{-2x}", "0", X * exp(-2 * X), sympy.Integer(0), "0", "1", 0.0, 1.0, None, "x e^-2x"),
        ("G8_005", "(x+1)(x+2)", "0", (X + 1) * (X + 2), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(481, 30), "Product of binomials"),
        ("G8_006", r"\pi x", "0", pi * X, sympy.Integer(0), "0", "1", 0.0, 1.0, pi**3 / 3, "pi * x"),
        ("G8_007", r"2\sqrt{x}", "0", 2 * sqrt(X), sympy.Integer(0), "0", "1", 0.0, 1.0, 2 * pi, "2*sqrt(x)"),
        ("G8_008", r"x\ln(x)", "0", X * log(X), sympy.Integer(0), "1", "e", 1.0, math.e, None, "x*ln(x)"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in par_81:
        cases.append(_make_case(cid, "8.1_parser_implicit_mult", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", ex, ["parser", "implicit_mult"], note))

    # 8.2 Nested brackets & structures (8)
    par_82 = [
        ("G8_009", r"\frac{1}{\sqrt{1 - x^2}}", "0", 1 / sqrt(1 - X**2), sympy.Integer(0), "0", r"\frac{1}{2}", 0.0, 0.5, pi * log(3) / 2, "Nested frac + sqrt"),
        ("G8_010", r"\frac{x^2 + 1}{x + 1}", "0", (X**2 + 1) / (X + 1), sympy.Integer(0), "0", "1", 0.0, 1.0, None, "Rational frac"),
        ("G8_011", r"\left(x + 1\right)^2", "0", (X + 1) ** 2, sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(31, 5), "\\left \\right"),
        ("G8_012", r"\sqrt[3]{x}", "0", X ** sympy.Rational(1, 3), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * sympy.Rational(3, 5), "\\sqrt[3]{x}"),
        ("G8_013", "e^{2x - 1}", "0", exp(2 * X - 1), sympy.Integer(0), "0", "1", 0.0, 1.0, None, "Nested exp brace"),
        ("G8_014", "2^{x}", "0", 2**X, sympy.Integer(0), "0", "2", 0.0, 2.0, 15 * pi / (2 * log(2)), "2^x"),
        ("G8_015", r"\frac{\sin(x)}{2 + \cos(x)}", "0", sin(X) / (2 + cos(X)), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, None, "Trig fraction"),
        ("G8_016", r"\displaystyle \left|x - 1\right|", "0", Abs(X - 1), sympy.Integer(0), "0", "2", 0.0, 2.0, pi * sympy.Rational(2, 3), "Display + abs bars"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in par_82:
        cases.append(_make_case(cid, "8.2_parser_nested", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", ex, ["parser", "nested"], note))

    # 8.3 Function symbols & exponent notation (6)
    par_83 = [
        ("G8_017", r"\sin^2 x", "0", sin(X) ** 2, sympy.Integer(0), "0", r"\pi", 0.0, math.pi, 3 * pi**2 / 8, "\\sin^2 x no parens"),
        ("G8_018", r"\sin^2(x)", "0", sin(X) ** 2, sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, 3 * pi**2 / 16, "\\sin^2(x) half-arch"),
        ("G8_019", r"\cos^3(x)", "0", cos(X) ** 3, sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, pi**2 * sympy.Rational(5, 32), "\\cos^3(x)"),
        ("G8_020", r"\ln x", "0", log(X), sympy.Integer(0), "1", "e", 1.0, math.e, pi * (E - 2), "\\ln x no parens"),
        ("G8_021", r"\log(x)", "0", log(X, 10), sympy.Integer(0), "1", "10", 1.0, 10.0, None, "\\log(x) base-10 convention"),
        ("G8_022", r"\exp(-x)", "0", exp(-X), sympy.Integer(0), "0", "1", 0.0, 1.0, pi * (1 - exp(-2)) / 2, "\\exp(-x)"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ex, note in par_83:
        cases.append(_make_case(cid, "8.3_parser_fn_notation", fl, gl, fs, gs, al, bl, av, bv, "explicit", "y=0", "horizontal", 0.0, "ok", "disk", ex, ["parser", "fn_notation"], note))

    # 8.4 Symbolic bounds & axis formatting variants (8)
    par_84 = [
        ("G8_023", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\frac{\pi}{2}", 0.0, math.pi / 2, "y=0", "horizontal", 0.0, pi**2 / 4, "Bound \\frac{\\pi}{2}"),
        ("G8_024", r"\cos(x) + 1", "0", cos(X) + 1, sympy.Integer(0), "0", r"2\pi", 0.0, 2 * math.pi, "y = 0", "horizontal", 0.0, 3 * pi**2, "Bound 2\\pi & 'y = 0'"),
        ("G8_025", "x", "0", X, sympy.Integer(0), "0", r"\sqrt{2}", 0.0, math.sqrt(2), "x-axis", "horizontal", 0.0, 2 * sqrt(2) * pi / 3, "Bound \\sqrt{2} & 'x-axis'"),
        ("G8_026", "e^x", "0", exp(X), sympy.Integer(0), "0", r"\ln(2)", 0.0, math.log(2), "y=0", "horizontal", 0.0, pi * sympy.Rational(3, 2), "Bound \\ln(2)"),
        ("G8_027", r"\frac{1}{x}", "0", 1 / X, sympy.Integer(0), "1", "e^2", 1.0, math.e**2, "y=0", "horizontal", 0.0, pi * (1 - exp(-2)), "Bound e^2"),
        ("G8_028", "x^2", "0", X**2, sympy.Integer(0), "0", "1", 0.0, 1.0, "y-axis", "vertical", 0.0, pi / 2, "'y-axis' alias"),
        ("G8_029", r"\sqrt{x}", "x^2", sqrt(X), X**2, "0", "1", 0.0, 1.0, r"x = -\frac{1}{2}", "vertical", -0.5, None, "Axis x = -1/2"),
        ("G8_030", r"\sin(x)", "0", sin(X), sympy.Integer(0), "0", r"\pi", 0.0, math.pi, r"y = \pi", "horizontal", math.pi, None, "Axis y = \\pi"),
    ]
    for cid, fl, gl, fs, gs, al, bl, av, bv, ax, atype, ac, ex, note in par_84:
        meth = "shell" if atype == "vertical" else ("disk" if gl == "0" else "washer")
        cases.append(_make_case(cid, "8.4_parser_bounds_axes", fl, gl, fs, gs, al, bl, av, bv, "explicit", ax, atype, ac, "ok", meth, ex, ["parser", "bounds_axes"], note))

    # =========================================================================
    # GROUP 9: Invalid Inputs, Domain Violations & Unbounded Auto-Detect (20)
    # =========================================================================
    err_9 = [
        # 9.1 Domain violations (8)
        ("G9_001", "9.1_domain_violation", r"\sqrt{-x}", "0", "1", "2", "explicit", "y=0", "error", "sqrt(-x) on [1, 2]"),
        ("G9_002", "9.1_domain_violation", r"\ln(x)", "0", "-2", "-1", "explicit", "y=0", "error", "ln(x) on [-2, -1]"),
        ("G9_003", "9.1_domain_violation", r"\frac{1}{x}", "0", "-1", "1", "explicit", "y=0", "error", "Pole 1/x on [-1, 1]"),
        ("G9_004", "9.1_domain_violation", r"\arcsin(x)", "0", "0", "2", "explicit", "y=0", "error", "arcsin(x) outside [-1, 1]"),
        ("G9_005", "9.1_domain_violation", r"\tan(x)", "0", "0", r"\pi", "explicit", "y=0", "error", "tan(x) pole at pi/2"),
        ("G9_006", "9.1_domain_violation", r"\sqrt{1 - x^2}", "0", "2", "3", "explicit", "y=0", "error", "sqrt(1-x^2) on [2, 3]"),
        ("G9_007", "9.1_domain_violation", r"\frac{1}{(x-1)^2}", "0", "0", "2", "explicit", "y=0", "error", "Pole at x=1"),
        ("G9_008", "9.1_domain_violation", r"\sec(x)", "0", "0", r"\pi", "explicit", "y=0", "error", "sec(x) pole at pi/2"),
        # 9.2 Malformed syntax (7)
        ("G9_009", "9.2_syntax_error", "", "0", "0", "1", "explicit", "y=0", "error", "Empty f(x)"),
        ("G9_010", "9.2_syntax_error", r"\frac{1}{x+1", "0", "0", "1", "explicit", "y=0", "error", "Missing closing brace"),
        ("G9_011", "9.2_syntax_error", "(x+1))", "0", "0", "1", "explicit", "y=0", "error", "Extra closing paren"),
        ("G9_012", "9.2_syntax_error", r"\foo(x)", "0", "0", "1", "explicit", "y=0", "error", "Unknown command \\foo"),
        ("G9_013", "9.2_syntax_error", "x^2 + y^2", "0", "0", "1", "explicit", "y=0", "error", "Multiple variables x and y"),
        ("G9_014", "9.2_syntax_error", "x + * 2", "0", "0", "1", "explicit", "y=0", "error", "Dangling operator"),
        ("G9_015", "9.2_syntax_error", "x", "0", "abc", "1", "explicit", "y=0", "error", "Non-numeric bound abc"),
        # 9.3 Unbounded auto-detect (5)
        ("G9_016", "9.3_auto_unbounded", "e^x", "x", None, None, "auto", "y=0", "error", "0 roots"),
        ("G9_017", "9.3_auto_unbounded", "x^3", "2", None, None, "auto", "y=0", "error", "Only 1 real root"),
        ("G9_018", "9.3_auto_unbounded", r"\sin(x)", "0", None, None, "auto", "y=0", "error", "Infinitely many intersections"),
        ("G9_019", "9.3_auto_unbounded", "x^2 + 1", "0", None, None, "auto", "y=0", "error", "0 real intersections"),
        ("G9_020", "9.3_auto_unbounded", "x^2", "0", None, None, "auto", "y=0", "error", "Only 1 tangent root"),
    ]
    for cid, cat, fl, gl, al, bl, bm, ax, st, note in err_9:
        cases.append(_make_case(cid, cat, fl, gl, None, None, al, bl, None, None, bm, ax, "horizontal", 0.0, st, "none", None, ["error", cat], note, timeout_sec=10.0))

    assert len(cases) == 320, f"Expected 320 cases, got {len(cases)}"
    assert len({c["id"] for c in cases}) == 320, "Duplicate case IDs"
    seen: dict[tuple, str] = {}
    dups: list[str] = []
    for c in cases:
        sig = (c["f_latex"], c["g_latex"], c["a"], c["b"], c["bound_mode"], c["axis"])
        if sig in seen:
            dups.append(f"{seen[sig]} vs {c['id']}: {sig}")
        seen[sig] = c["id"]
    assert not dups, "Duplicate case inputs:\n" + "\n".join(dups)
    return cases


def main() -> None:
    cases = build_dataset()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    print(f"Wrote {len(cases)} verified cases to {OUT_PATH}")


if __name__ == "__main__":
    main()
