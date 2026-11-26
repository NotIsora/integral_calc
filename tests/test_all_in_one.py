"""Verification suite for the standalone all-in-one solid_of_revolution.py script."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import sympy

import solid_of_revolution as sor

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "solid_of_revolution.py"


def test_standalone_has_no_local_imports():
    """Verify solid_of_revolution.py never imports from core or interfaces."""
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in ("core", "interfaces"), f"Forbidden local import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in ("core", "interfaces"), f"Forbidden local import from: {node.module}"


def test_all_in_one_engine_benchmarks():
    r_poly = sor.calculate_solid_volume("x", "x^2")
    assert r_poly.exact_volume == sympy.Rational(2, 15) * sympy.pi

    r_trig = sor.calculate_solid_volume(r"\sin(x)", "0", a_latex="0", b_latex=r"\pi")
    assert r_trig.exact_volume == sympy.pi**2 / 2

    r_multi = sor.calculate_solid_volume("x^3", "x")
    assert r_multi.exact_volume == sympy.Rational(8, 21) * sympy.pi

    r_trans = sor.calculate_solid_volume("e^x", "2x + 2")
    assert r_trans.used_numerical_fallback is True
    assert r_trans.numeric_volume == pytest.approx(35.693311, rel=1e-5)

    r_cross = sor.calculate_solid_volume("x", "-1", a_latex="0", b_latex="2")
    assert any("axis crossing" in w.lower() for w in r_cross.warnings)
    assert r_cross.exact_volume == sympy.Rational(10, 3) * sympy.pi

    r_shell = sor.calculate_solid_volume(r"\sqrt{x}", "x^2", axis="x=0")
    assert r_shell.exact_volume == sympy.Rational(3, 10) * sympy.pi

    with pytest.raises(sor.DomainError):
        sor.calculate_solid_volume(r"\frac{1}{x}", "0", a_latex="-1", b_latex="1")

    with pytest.raises(sor.DomainError):
        sor.calculate_solid_volume(r"\tan(x)", "0", a_latex="0", b_latex=r"\pi")

    with pytest.raises(sor.LatexParseError):
        sor.parse_latex_expr("sin(x)")


def test_all_in_one_visualizers(tmp_path: Path):
    res = sor.calculate_solid_volume("x", "x^2")
    fig2d = sor.create_2d_figure_plotly(res)
    fig3d = sor.create_3d_figure_plotly(res)
    assert len(fig2d.data) >= 3
    assert len(fig3d.data) >= 3
    assert fig2d.layout.legend.y == -0.2
    assert len(fig2d.layout.annotations) == 0

    out_png = sor.export_matplotlib_plots(res, tmp_path / "all_in_one.png")
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_all_in_one_cli_flag_and_interactive():
    flag_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--f", "x^2", "--g", r"\sqrt{x}", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(flag_proc.stdout)
    assert payload["numeric_volume"] == pytest.approx(3 * math.pi / 10, rel=1e-9)
    assert payload["exact_volume_str"] == "3*pi/10"

    inter_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH)],
        input="x^3\nx\n\n\ny=0\n\nn\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert "8*pi/21" in inter_proc.stdout


def test_all_in_one_streamlit_gui():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(SCRIPT_PATH), default_timeout=25).run()
    assert not at.exception
    assert len(at.button) == 6
    assert len(at.slider) == 0
    assert len(at.metric) >= 2

    at.button(key="preset_4").click().run()
    assert not at.exception
    assert len(at.warning) >= 1
