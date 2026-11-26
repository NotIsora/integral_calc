"""End-to-end CLI tests (flag mode + interactive stdin/stdout) across 18 representative cases."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_PATH = str(REPO_ROOT / "interfaces" / "cli.py")


def _run_cli_flags(args: list[str], expect_code: int = 0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, CLI_PATH, *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == expect_code, f"CLI exited {proc.returncode}; stderr={proc.stderr!r}; stdout={proc.stdout!r}"
    return proc


@pytest.mark.parametrize(
    "args,expected_vol,expected_exact",
    [
        (["--f", "x + 1", "--g", "x^2 + 2", "--a", "0", "--b", "2", "--json"], 82 * math.pi / 5, "82*pi/5"),
        (["--f", r"\sin(x)", "--g", "0", "--a", "0", "--b", r"\pi", "--json"], math.pi**2 / 2, "pi**2/2"),
        (["--f", r"\cosh(x)", "--g", r"\sinh(x)", "--a", "0", "--b", "1", "--json"], math.pi, "pi"),
        (["--f", "x^2", "--g", r"\sqrt{x}", "--json"], 3 * math.pi / 10, "3*pi/10"),
        (["--f", "x^3", "--g", "x", "--json"], 8 * math.pi / 21, "8*pi/21"),
        (["--f", "x^3", "--g", "x", "--interval", "0", "--json"], 4 * math.pi / 21, "4*pi/21"),
        (["--f", r"\sqrt{x}", "--g", "x^2", "--axis", "x=0", "--json"], 3 * math.pi / 10, "3*pi/10"),
        (["--f", "x^2", "--g", "0", "--a", "-2", "--b", "-1", "--axis", "x=0", "--json"], 15 * math.pi / 2, "15*pi/2"),
        (["--f", "x^2", "--g", "x", "--a", "0", "--b", "1", "--axis", "y=2", "--json"], 8 * math.pi / 15, "8*pi/15"),
        (["--f", r"\sqrt{x}", "--g", "x^2", "--a", "0", "--b", "1", "--axis", "x=2", "--json"], 31 * math.pi / 30, "31*pi/30"),
        (["--f", "2", "--g", "-1", "--a", "0", "--b", "3", "--axis", "y=0", "--json"], 12 * math.pi, "12*pi"),
        (["--f", "e^x", "--g", "2x + 2", "--json"], 35.693311, None),
        (["--f", "x^x", "--g", "0", "--a", "1", "--b", "2", "--json"], 15.425733, None),
    ],
)
def test_cli_flag_mode_e2e(args: list[str], expected_vol: float, expected_exact: str | None):
    proc = _run_cli_flags(args, expect_code=0)
    data = json.loads(proc.stdout)
    assert data["numeric_volume"] == pytest.approx(expected_vol, rel=1e-5)
    if expected_exact is not None:
        assert data["exact_volume_str"] == expected_exact


@pytest.mark.parametrize(
    "args",
    [
        ["--f", r"\frac{1}{x}", "--g", "0", "--a", "-1", "--b", "1", "--json"],
        ["--f", "x^2 + 1", "--g", "0", "--json"],
        ["--f", r"\foo(x)", "--g", "0", "--a", "0", "--b", "1", "--json"],
        ["--f", "x", "--g", "0", "--a", "0", "--b", "1", "--axis", "y=x", "--json"],
    ],
)
def test_cli_flag_mode_errors_e2e(args: list[str]):
    proc = _run_cli_flags(args, expect_code=1)
    data = json.loads(proc.stdout)
    assert "error" in data and data["error"]


def test_cli_interactive_mode_e2e():
    stdin_payload = "x\nx^2\n\n\ny=0\nn\n"
    proc = subprocess.run(
        [sys.executable, CLI_PATH],
        cwd=str(REPO_ROOT),
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert "2*pi/15" in proc.stdout
    assert "0.418879" in proc.stdout
