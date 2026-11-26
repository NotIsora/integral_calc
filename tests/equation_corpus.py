"""Curated 100-equation test corpus across 10 mathematical categories."""

from __future__ import annotations

from dataclasses import dataclass

import sympy

from core.exceptions import (
    DomainError,
    InsufficientIntersectionsError,
    LatexParseError,
)


@dataclass(frozen=True)
class EquationCase:
    """Single equation specification for both Python engine and Streamlit GUI testing."""

    case_id: str
    category: str
    f_latex: str
    g_latex: str
    a_latex: str | None = None
    b_latex: str | None = None
    axis: str = "y=0"
    search_range: tuple[float, float] = (-50.0, 50.0)
    expected_error: type[Exception] | None = None
    expect_warning_substr: str | None = None
    expected_exact: sympy.Expr | None = None
    rel_tol: float = 1e-4


EQUATION_CORPUS: list[EquationCase] = [
    # ------------------------------------------------------------------
    # Category 1: Logarithms (10)
    # ------------------------------------------------------------------
    EquationCase("log_01_ln_x", "Logarithms", r"\ln(x)", "0", "1", "e", expected_exact=sympy.pi * (sympy.E - 2)),
    EquationCase("log_02_ln_vs_linear_auto", "Logarithms", r"\ln(x)", "x - 2", search_range=(-10.0, 10.0)),
    EquationCase("log_03_ln_x_plus_1", "Logarithms", r"\ln(x + 1)", "0", "0", "2"),
    EquationCase("log_04_ln_x2_plus_1_auto", "Logarithms", r"\ln(x^2 + 1)", "1"),
    EquationCase("log_05_ln_vs_inv_x", "Logarithms", r"\ln(x)", r"\frac{1}{x}", "1", "3"),
    EquationCase("log_06_log10_x", "Logarithms", r"\log_{10}(x)", "0", "1", "10"),
    EquationCase("log_07_ln_vs_ln2x", "Logarithms", r"\ln(x)", r"\ln(2x)", "1", "e"),
    EquationCase("log_08_x_ln_x", "Logarithms", r"x \ln(x)", "0", "1", "e"),
    EquationCase(
        "log_09_ln_axis_crossing",
        "Logarithms",
        r"\ln(x)",
        "-1",
        r"e^{-1}",
        "e",
        expect_warning_substr="axis crossing",
    ),
    EquationCase(
        "log_10_ln_vertical_shell",
        "Logarithms",
        r"\ln(x)",
        "0",
        "1",
        "e",
        axis="x=0",
        expected_exact=sympy.pi * (sympy.E**2 + 1) / 2,
    ),
    # ------------------------------------------------------------------
    # Category 2: Trigonometric (12)
    # ------------------------------------------------------------------
    EquationCase("trig_01_sin_arch", "Trigonometric", r"\sin(x)", "0", "0", r"\pi", expected_exact=sympy.pi**2 / 2),
    EquationCase(
        "trig_02_cos_arch",
        "Trigonometric",
        r"\cos(x)",
        "0",
        r"-\frac{\pi}{2}",
        r"\frac{\pi}{2}",
        expected_exact=sympy.pi**2 / 2,
    ),
    EquationCase(
        "trig_03_tan_quarter_pi",
        "Trigonometric",
        r"\tan(x)",
        "0",
        "0",
        r"\frac{\pi}{4}",
        expected_exact=sympy.pi * (1 - sympy.pi / 4),
    ),
    EquationCase("trig_04_sin_vs_cos_first", "Trigonometric", r"\sin(x)", r"\cos(x)", "0", r"\frac{\pi}{4}"),
    EquationCase(
        "trig_05_sin_vs_cos_pi_crossing",
        "Trigonometric",
        r"\sin(x)",
        r"\cos(x)",
        "0",
        r"\pi",
        expect_warning_substr="axis crossing",
    ),
    EquationCase(
        "trig_06_sec_vs_1",
        "Trigonometric",
        r"\sec(x)",
        "1",
        r"-\frac{\pi}{4}",
        r"\frac{\pi}{4}",
        expected_exact=sympy.pi * (2 - sympy.pi / 2),
    ),
    EquationCase(
        "trig_07_sin_squared",
        "Trigonometric",
        r"\sin^2(x)",
        "0",
        "0",
        r"\pi",
        expected_exact=3 * sympy.pi**2 / 8,
    ),
    EquationCase(
        "trig_08_sin2x_vs_sinx",
        "Trigonometric",
        r"\sin(2x)",
        r"\sin(x)",
        "0",
        r"\pi",
        expect_warning_substr="axis crossing",
    ),
    EquationCase("trig_09_shifted_cos", "Trigonometric", r"2 + \cos(x)", "1", "0", r"2\pi"),
    EquationCase("trig_10_tan_vs_x", "Trigonometric", r"\tan(x)", "x", "0", r"\frac{\pi}{4}"),
    EquationCase("trig_11_sin_vs_half_x_auto", "Trigonometric", r"\sin(x)", r"\frac{x}{2}", search_range=(-10.0, 10.0)),
    EquationCase(
        "trig_12_cos_vertical_shell",
        "Trigonometric",
        r"\cos(x)",
        "0",
        "0",
        r"\frac{\pi}{2}",
        axis="x=0",
        expected_exact=2 * sympy.pi * (sympy.pi / 2 - 1),
    ),
    # ------------------------------------------------------------------
    # Category 3: Inverse Trigonometric (8)
    # ------------------------------------------------------------------
    EquationCase("invtrig_01_arctan", "Inverse Trig", r"\arctan(x)", "0", "0", "1"),
    EquationCase("invtrig_02_arcsin", "Inverse Trig", r"\arcsin(x)", "0", "0", "1"),
    EquationCase("invtrig_03_arccos", "Inverse Trig", r"\arccos(x)", "0", "0", "1"),
    EquationCase("invtrig_04_arctan_vs_half_x", "Inverse Trig", r"\arctan(x)", r"\frac{x}{2}", "0", "2"),
    EquationCase("invtrig_05_arcsin_vs_x", "Inverse Trig", r"\arcsin(x)", "x", "0", "1"),
    EquationCase("invtrig_06_arctan_vs_pi4", "Inverse Trig", r"\arctan(x)", r"\frac{\pi}{4}", "0", "1"),
    EquationCase("invtrig_07_arccos_vs_arcsin", "Inverse Trig", r"\arccos(x)", r"\arcsin(x)", "0", "1"),
    EquationCase("invtrig_08_arctan_vertical_shell", "Inverse Trig", r"\arctan(x)", "0", "0", "1", axis="x=0"),
    # ------------------------------------------------------------------
    # Category 4: Exponentials (10)
    # ------------------------------------------------------------------
    EquationCase(
        "exp_01_ex",
        "Exponentials",
        "e^x",
        "0",
        "0",
        "1",
        expected_exact=sympy.pi * (sympy.E**2 - 1) / 2,
    ),
    EquationCase("exp_02_e_neg_x", "Exponentials", "e^{-x}", "0", "0", "2"),
    EquationCase("exp_03_ex_vs_e_neg_x", "Exponentials", "e^x", "e^{-x}", "0", "1"),
    EquationCase("exp_04_ex_vs_2x_plus_2_auto", "Exponentials", "e^x", "2x + 2"),
    EquationCase("exp_05_2x_vs_linear", "Exponentials", "2^x", "x + 1", "0", "2"),
    EquationCase("exp_06_gaussian_disk", "Exponentials", "e^{-x^2}", "0", "0", "1"),
    EquationCase("exp_07_damped_sine", "Exponentials", r"e^{-x}\sin(x)", "0", "0", r"\pi"),
    EquationCase("exp_08_ex_vs_3_ln3", "Exponentials", "e^x", "3", "0", r"\ln(3)"),
    EquationCase("exp_09_e_neg_x_vs_half", "Exponentials", "e^{-x}", r"\frac{1}{2}", "0", "2"),
    EquationCase(
        "exp_10_gaussian_vertical_shell",
        "Exponentials",
        "e^{-x^2}",
        "0",
        "0",
        "1",
        axis="x=0",
        expected_exact=sympy.pi * (1 - sympy.exp(-1)),
    ),
    # ------------------------------------------------------------------
    # Category 5: Hyperbolic (8)
    # ------------------------------------------------------------------
    EquationCase("hyp_01_cosh", "Hyperbolic", r"\cosh(x)", "0", "-1", "1"),
    EquationCase("hyp_02_sinh", "Hyperbolic", r"\sinh(x)", "0", "0", "1"),
    EquationCase("hyp_03_tanh", "Hyperbolic", r"\tanh(x)", "0", "0", "2"),
    EquationCase("hyp_04_cosh_vs_2_auto", "Hyperbolic", r"\cosh(x)", "2", search_range=(-10.0, 10.0)),
    EquationCase("hyp_05_cosh_vs_sinh", "Hyperbolic", r"\cosh(x)", r"\sinh(x)", "0", "1"),
    EquationCase("hyp_06_tanh_vs_half_x_auto", "Hyperbolic", r"\tanh(x)", r"\frac{x}{2}", search_range=(-10.0, 10.0)),
    EquationCase("hyp_07_sinh_vs_x", "Hyperbolic", r"\sinh(x)", "x", "0", "1"),
    EquationCase("hyp_08_cosh_vs_1_shell", "Hyperbolic", r"\cosh(x)", "1", "0", "1", axis="x=0"),
    # ------------------------------------------------------------------
    # Category 6: Polynomials & Multi-Root Auto-Bounds (10)
    # ------------------------------------------------------------------
    EquationCase("poly_01_x_vs_x2", "Polynomials", "x", "x^2", expected_exact=sympy.Rational(2, 15) * sympy.pi),
    EquationCase("poly_02_x3_vs_x", "Polynomials", "x^3", "x", expected_exact=sympy.Rational(8, 21) * sympy.pi),
    EquationCase("poly_03_parabolas", "Polynomials", "4 - x^2", "x^2"),
    EquationCase("poly_04_shifted_quad", "Polynomials", "x^2 - 4x + 5", "2"),
    EquationCase("poly_05_x4_vs_x2", "Polynomials", "x^4", "x^2", expected_exact=sympy.Rational(8, 45) * sympy.pi),
    EquationCase("poly_06_arch", "Polynomials", "2x - x^2", "0", expected_exact=sympy.Rational(16, 15) * sympy.pi),
    EquationCase("poly_07_cubic_roots", "Polynomials", "x^3 - 3x", "0"),
    EquationCase("poly_08_vertex_shift", "Polynomials", "(x - 1)^2", "4"),
    EquationCase(
        "poly_09_symmetric_axis_cross",
        "Polynomials",
        "1 - x^2",
        "x^2 - 1",
        expect_warning_substr="axis crossing",
    ),
    EquationCase("poly_10_shifted_axis_neg1", "Polynomials", "x^2", "2x", axis="y=-1"),
    # ------------------------------------------------------------------
    # Category 7: Radicals & Fractional Powers (10)
    # ------------------------------------------------------------------
    EquationCase("rad_01_sqrt_vs_x2", "Radicals", r"\sqrt{x}", "x^2", expected_exact=sympy.Rational(3, 10) * sympy.pi),
    EquationCase("rad_02_sqrt_vs_x", "Radicals", r"\sqrt{x}", "x", expected_exact=sympy.pi / 6),
    EquationCase("rad_03_unit_sphere", "Radicals", r"\sqrt{1 - x^2}", "0", "-1", "1", expected_exact=sympy.Rational(4, 3) * sympy.pi),
    EquationCase("rad_04_napkin_ring", "Radicals", r"\sqrt{4 - x^2}", "1", expected_exact=4 * sympy.sqrt(3) * sympy.pi),
    EquationCase("rad_05_sqrt_x_plus_1", "Radicals", r"\sqrt{x + 1}", "0", "0", "3", expected_exact=sympy.Rational(15, 2) * sympy.pi),
    EquationCase("rad_06_cbrt_vs_x", "Radicals", "x^{1/3}", "x", "0", "1"),
    EquationCase("rad_07_sqrt_vs_half_x", "Radicals", r"\sqrt{x}", r"\frac{x}{2}"),
    EquationCase("rad_08_hyperbola_auto", "Radicals", r"\sqrt{1 + x^2}", "2"),
    EquationCase("rad_09_spherical_shell", "Radicals", r"\sqrt{9 - x^2}", r"\sqrt{4 - x^2}", "-2", "2", expected_exact=20 * sympy.pi),
    EquationCase("rad_10_sqrt_vertical_shell_shifted", "Radicals", r"\sqrt{x}", "0", "0", "4", axis="x=-1"),
    # ------------------------------------------------------------------
    # Category 8: Rational & Algebraic Curves (10)
    # ------------------------------------------------------------------
    EquationCase("rat_01_inv_x", "Rationals", r"\frac{1}{x}", "0", "1", "2", expected_exact=sympy.pi / 2),
    EquationCase("rat_02_lorentzian", "Rationals", r"\frac{1}{1 + x^2}", "0", "0", "1"),
    EquationCase("rat_03_inv_x_vs_inv_x2", "Rationals", r"\frac{1}{x}", r"\frac{1}{x^2}", "1", "2"),
    EquationCase("rat_04_x_over_x2_plus_1", "Rationals", r"\frac{x}{x^2 + 1}", "0", "0", "2"),
    EquationCase("rat_05_inv_sqrt_1_plus_x2", "Rationals", r"\frac{1}{\sqrt{1 + x^2}}", "0", "0", "1", expected_exact=sympy.pi**2 / 4),
    EquationCase("rat_06_crossing_rational", "Rationals", r"\frac{2}{x + 1}", "1", "0", "2"),
    EquationCase("rat_07_witch_auto", "Rationals", r"\frac{x^2}{x^2 + 1}", r"\frac{1}{2}"),
    EquationCase("rat_08_inv_x2_plus_4", "Rationals", r"\frac{1}{x^2 + 4}", "0", "-2", "2"),
    EquationCase("rat_09_linear_frac", "Rationals", r"\frac{x + 1}{x + 2}", r"\frac{1}{2}", "0", "2"),
    EquationCase("rat_10_lorentzian_shell", "Rationals", r"\frac{1}{1 + x^2}", "0", "0", "1", axis="x=0", expected_exact=sympy.pi * sympy.log(2)),
    # ------------------------------------------------------------------
    # Category 9: Mixed Transcendentals, |x|, & Shifted/Vertical Axes (12)
    # ------------------------------------------------------------------
    EquationCase("mix_01_abs_x_auto", "Mixed & Shifted", "|x|", "1", expected_exact=sympy.Rational(4, 3) * sympy.pi),
    EquationCase("mix_02_abs_macro_auto", "Mixed & Shifted", r"\abs{x - 1}", "2"),
    EquationCase(
        "mix_03_axis_crossing_linear",
        "Mixed & Shifted",
        "x",
        "-1",
        "0",
        "2",
        expect_warning_substr="axis crossing",
        expected_exact=sympy.Rational(10, 3) * sympy.pi,
    ),
    EquationCase(
        "mix_04_axis_crossing_sin",
        "Mixed & Shifted",
        r"\sin(x)",
        "-0.5",
        "0",
        r"\pi",
        expect_warning_substr="axis crossing",
    ),
    EquationCase("mix_05_x_sin_x", "Mixed & Shifted", r"x \sin(x)", "0", "0", r"\pi"),
    EquationCase("mix_06_x_exp_neg_x", "Mixed & Shifted", r"x e^{-x}", "0", "0", "2"),
    EquationCase("mix_07_fresnel_sin_x2", "Mixed & Shifted", r"\sin(x^2)", "0", "0", r"\sqrt{\pi}"),
    EquationCase("mix_08_x_to_x", "Mixed & Shifted", "x^x", "0", "1", "2"),
    EquationCase("mix_09_sqrt_sin_x", "Mixed & Shifted", r"\sqrt{\sin(x)}", "0", "0", r"\pi", expected_exact=2 * sympy.pi),
    EquationCase("mix_10_axis_above_region", "Mixed & Shifted", "e^x", "x + 2", "0", "1", axis="y=4"),
    EquationCase("mix_11_vertical_axis_right", "Mixed & Shifted", "x^2", "4", "0", "2", axis="x=3"),
    EquationCase("mix_12_cos_shifted_axis_neg1", "Mixed & Shifted", r"\cos(x)", r"\frac{1}{2}", r"-\frac{\pi}{3}", r"\frac{\pi}{3}", axis="y=-1"),
    # ------------------------------------------------------------------
    # Category 10: Error, Domain, Singularity & LaTeX Guardrails (10)
    # ------------------------------------------------------------------
    EquationCase("guard_01_no_intersections", "Guardrails", "x^2 + 1", "0", expected_error=InsufficientIntersectionsError),
    EquationCase("guard_02_single_tangent_root", "Guardrails", "x^2", "0", expected_error=InsufficientIntersectionsError),
    EquationCase("guard_03_identical_functions", "Guardrails", "x^2", "x^2", expected_error=InsufficientIntersectionsError),
    EquationCase("guard_04_sqrt_negative_domain", "Guardrails", r"\sqrt{x}", "0", "-2", "-1", expected_error=DomainError),
    EquationCase("guard_05_ln_negative_domain", "Guardrails", r"\ln(x)", "0", "-3", "-1", expected_error=DomainError),
    EquationCase("guard_06_pole_inv_x_divergent", "Guardrails", r"\frac{1}{x}", "0", "-1", "1", expected_error=DomainError),
    EquationCase("guard_07_pole_tan_x_divergent", "Guardrails", r"\tan(x)", "0", "0", r"\pi", expected_error=DomainError),
    EquationCase(
        "guard_08_decorated_latex_wrappers",
        "Guardrails",
        r"$f(x) = \displaystyle \left(\sin(x)\right)$",
        r"\[y = 0\]",
        "0",
        r"\pi",
        expected_exact=sympy.pi**2 / 2,
    ),
    EquationCase("guard_09_multivariable_error", "Guardrails", "x + y", "0", "0", "1", expected_error=LatexParseError),
    EquationCase("guard_10_unknown_command_error", "Guardrails", r"\badcmd(x)", "0", "0", "1", expected_error=LatexParseError),
]

assert len(EQUATION_CORPUS) == 100, f"Expected 100 cases, got {len(EQUATION_CORPUS)}"
assert len({c.case_id for c in EQUATION_CORPUS}) == 100, "Duplicate case_id found in EQUATION_CORPUS"
