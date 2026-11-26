"""320-case parametrized verification suite + 30 property-based invariance checks."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest
import sympy

from core import calculate_solid_volume
from tests._case_runner import TimedCaseRunner
from tests.oracle import is_numeric_match, is_symbolic_match
from tests.run_300_report import write_test_report

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "revolution_300.json"
CASES: list[dict] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runner():
    client = TimedCaseRunner()
    records: list[tuple[dict, dict, bool, str]] = []
    t_start = time.perf_counter()
    yield client, records
    if len(records) >= 300:
        write_test_report(records, time.perf_counter() - t_start)
    client.close()


def evaluate_case_outcome(case: dict, res: dict) -> tuple[bool, str]:
    """Compare a runner response against the case expectation. Returns ``(passed, reason)``."""
    expected_status = case["expected_status"]
    actual_status = res["status"]

    if actual_status == "timeout":
        return False, f"Timed out after {res['elapsed']:.2f}s"
    if actual_status == "crash":
        return False, f"Unhandled crash {res['exc_type']}: {res['exc_msg']}"

    if expected_status in ("error", "unsupported", "divergent"):
        if actual_status == "calc_error":
            return True, "OK"
        return (
            False,
            f"Expected {expected_status} (CalculatorError), but engine returned V={res.get('numeric_volume')}",
        )

    # Expected valid calculation ("ok" or "warning_self_intersect")
    if actual_status != "ok":
        return False, f"Unexpected {res.get('exc_type')}: {res.get('exc_msg')}"

    if expected_status == "warning_self_intersect" and not res.get("warnings"):
        return False, "Expected self-intersection warning, but warnings list was empty"

    actual_num = res["numeric_volume"]
    expected_num = case["expected_numeric"]
    if expected_num is not None and not is_numeric_match(actual_num, expected_num):
        return (
            False,
            f"Numeric mismatch: actual={actual_num:.10g}, expected={expected_num:.10g}, "
            f"diff={abs(actual_num - expected_num):.3e}",
        )

    # Tier 2 symbolic equivalence check when both actual and expected exact expressions exist
    if case.get("expected_exact_sympy") and res.get("exact_volume_str"):
        actual_sym = sympy.sympify(res["exact_volume_str"])
        expected_sym = sympy.sympify(case["expected_exact_sympy"])
        if not is_symbolic_match(actual_sym, expected_sym):
            return False, f"Symbolic mismatch: actual={actual_sym}, expected={expected_sym}"

    return True, "OK"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_revolution_300_case(case: dict, runner):
    client, records = runner
    res = client.run_case(case)
    passed, reason = evaluate_case_outcome(case, res)
    records.append((case, res, passed, reason))
    assert passed, f"[{case['id']} | {case['category']}] {reason}"


# ---------------------------------------------------------------------------
# Tier 3: Property-Based Invariance Checks (30 checks)
# ---------------------------------------------------------------------------

_SYMMETRY_SAMPLES = [
    ("x", "x^2", "0", "1", "y=0"),
    (r"\sin(x)", r"\cos(x)", "0", r"\frac{\pi}{2}", "y=0"),
    ("e^x", "e^{-x}", "0", "1", "y=0"),
    (r"\sqrt{x}", "x^2", "0", "1", "x=0"),
    ("x^2 + 1", "2x + 1", "1", "3", "x=-1"),
    (r"\ln(x)", "0", "1", "e", "y=-1"),
    ("4 - x^2", "x^2", "-1", "1", "y=3"),
    ("x", "-1", "0", "2", "y=0"),
    (r"\cosh(x)", r"\sinh(x)", "0", "1", "y=0"),
    (r"\frac{1}{x}", r"\frac{1}{x^2}", "1", "2", "x=0"),
]


@pytest.mark.parametrize("f_tex,g_tex,a_tex,b_tex,axis", _SYMMETRY_SAMPLES)
def test_invariance_function_swap_symmetry(f_tex: str, g_tex: str, a_tex: str, b_tex: str, axis: str):
    v1 = calculate_solid_volume(f_tex, g_tex, a_tex, b_tex, axis=axis).numeric_volume
    v2 = calculate_solid_volume(g_tex, f_tex, a_tex, b_tex, axis=axis).numeric_volume
    assert v1 == pytest.approx(v2, rel=1e-9, abs=1e-10)


_VERTICAL_SHIFT_SAMPLES = [
    ("x", "x^2", "0", "1", 2),
    (r"\sin(x)", "0", "0", r"\pi", 3),
    ("e^x", "1", "0", "1", -2),
    ("4 - x^2", "0", "-1", "1", 5),
    (r"\ln(x)", "0", "1", "e", 4),
    (r"\frac{1}{x}", "0", "1", "2", -3),
    ("x^3", "x", "0", "1", 2),
]


@pytest.mark.parametrize("f_tex,g_tex,a_tex,b_tex,k", _VERTICAL_SHIFT_SAMPLES)
def test_invariance_vertical_translation(f_tex: str, g_tex: str, a_tex: str, b_tex: str, k: int):
    v_base = calculate_solid_volume(f_tex, g_tex, a_tex, b_tex, axis="y=0").numeric_volume
    v_shift = calculate_solid_volume(f"({f_tex}) + ({k})", f"({g_tex}) + ({k})", a_tex, b_tex, axis=f"y={k}").numeric_volume
    assert v_base == pytest.approx(v_shift, rel=1e-8, abs=1e-9)


_HORIZONTAL_SHIFT_SAMPLES = [
    ("x^2", "0", "0", "1", 2),
    ("x", "x^2", "0", "1", 3),
    ("e^x", "0", "0", "1", -1),
    (r"\sin(x)", "0", "0", r"\pi", 2),
    (r"\frac{1}{x}", "0", "1", "2", 1),
    ("4 - x^2", "0", "0", "2", -2),
    ("2x + 1", "1", "0", "2", 4),
]


@pytest.mark.parametrize("f_tex,g_tex,a_expr,b_expr,k", _HORIZONTAL_SHIFT_SAMPLES)
def test_invariance_horizontal_translation_vertical_axis(f_tex: str, g_tex: str, a_expr: str, b_expr: str, k: int):
    v_base = calculate_solid_volume(f_tex, g_tex, a_expr, b_expr, axis="x=0").numeric_volume
    f_shifted = f"({f_tex})".replace("x", f"(x - ({k}))")
    g_shifted = f"({g_tex})".replace("x", f"(x - ({k}))")
    v_shift = calculate_solid_volume(
        f_shifted,
        g_shifted,
        f"({a_expr}) + ({k})",
        f"({b_expr}) + ({k})",
        axis=f"x={k}",
    ).numeric_volume
    assert v_base == pytest.approx(v_shift, rel=1e-8, abs=1e-9)


_SCALING_SAMPLES = [
    ("x", "x^2", "0", "1", 2),
    (r"\sin(x)", "0", "0", r"\pi", 3),
    ("e^x", "1", "0", "1", 2),
    (r"\sqrt{x}", "0", "0", "4", 5),
    (r"\frac{1}{x}", "0", "1", "2", 2),
    ("4 - x^2", "0", "-2", "2", 3),
]


@pytest.mark.parametrize("f_tex,g_tex,a_tex,b_tex,k", _SCALING_SAMPLES)
def test_invariance_quadratic_scaling(f_tex: str, g_tex: str, a_tex: str, b_tex: str, k: int):
    v_base = calculate_solid_volume(f_tex, g_tex, a_tex, b_tex, axis="y=0").numeric_volume
    v_scaled = calculate_solid_volume(f"{k}*({f_tex})", f"{k}*({g_tex})", a_tex, b_tex, axis="y=0").numeric_volume
    assert v_scaled == pytest.approx((k**2) * v_base, rel=1e-8, abs=1e-9)
