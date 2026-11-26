# Phase 0 — Codebase Test Context (`TEST_CONTEXT.md`)

This document records the exact public entry points, supported syntax, edge-case behavior, and timeout policies observed in the codebase prior to generating and running the 300+ test-case suite.

## 1. Entry Points

- **Python Core API** (`core/__init__.py`):
  - `calculate_solid_volume(f_latex, g_latex, a_latex=None, b_latex=None, axis="y=0", search_range=(-50.0, 50.0), interval_index=None, symbolic_timeout=4.0) -> VolumeResult`
  - Returns `VolumeResult` containing `exact_volume`, `exact_volume_latex`, `numeric_volume`, `numeric_error`, `total_integral_latex`, `used_numerical_fallback`, `sub_intervals`, `bounds`, and `warnings`.
- **CLI End-to-End Entry Point** (`interfaces/cli.py`):
  - Flag mode: `python interfaces/cli.py --f "..." --g "..." [--a "..." --b "..."] [--axis "y=0"] [--interval N] [--search-range "-50,50"] [--timeout 4.0] [--json]`
  - Interactive mode: stdin/stdout loop when `--f` and `--g` are omitted.
  - Also mirrored in the standalone all-in-one script `solid_of_revolution.py`.

## 2. Supported Axis Syntax (`core/parser.py::parse_axis`)

- **Horizontal axes** (`axis_type = "horizontal"`): `"y=0"`, `"y = c"`, `"x-axis"`, `"xaxis"` (where `c` parses as a finite real LaTeX constant).
- **Vertical axes** (`axis_type = "vertical"`): `"x=0"`, `"x = c"`, `"y-axis"`, `"yaxis"` (where `c` parses as a finite real LaTeX constant).
- **Unsupported axis formats**: `"Ox"`, `"Oy"`, and oblique lines (`"y = x"`, `"y = 2x - 5"`, `"x + y = 10"`, `"Ax + By + C = 0"`) raise `LatexParseError` by design.

## 3. Edge-Case & Syntax Conventions Observed

- **LaTeX-only parser**: `parse_latex_expr` requires LaTeX commands (`\sin(x)`, `\sqrt{x}`, `\ln(x)`, `\log(x)`, `\pi`). It strips `$...$`, `\[...\]`, `f(x)=`, `y=`, `\left`, `\right`, `\displaystyle`, `\operatorname{...}`, and `\abs{...}`.
  - `\ln(x)` -> natural logarithm $\ln(x)$ (base $e$).
  - `\log(x)` and `\log_{10}(x)` -> base-10 logarithm $\log_{10}(x)$.
  - Single free variable (e.g., `y^2 + 1` or `t^2`) is normalized to `x`; expressions with $>1$ free symbol raise `LatexParseError`.
- **Horizontal axis-crossing (self-intersection)**:
  - When $(f(x)-c)(g(x)-c) < 0$ on a sub-interval, `core/integrator.py` emits `"Axis crossing detected..."` in `warnings`, sets `method = "envelope"`, splits at $(f-c)+(g-c) = 0$, and computes the true geometric union volume $\pi \int \max((f-c)^2, (g-c)^2)\,dx$.
- **Vertical axis-crossing (self-intersection)**:
  - When $a < c < b$, `core/integrator.py` emits `"Region crosses the vertical axis..."` in `warnings`, splits at $x = c$, and sums $2\pi \int |x-c| |f-g|\,dx$.
- **Degenerate bounds & identical functions**:
  - `a == b` and `a > b` raise `BoundResolutionError`.
  - Auto-detection with $f \equiv g$ raises `InsufficientIntersectionsError`.
  - Explicit bounds with $f \equiv g$ (e.g., $\sin^2 x + \cos^2 x$ vs $1$ or $0$ vs $0$): expected $V = 0$ (tested honestly in Group 5.4 to verify whether current code returns `0` or raises `DomainError` when `f - g == 0`).
- **Oblique axes (Group 6)** and **infinite bounds `\infty` / `-\infty` (Group 7.1–7.2)**:
  - Unsupported by current design (`LatexParseError`). Marked `expected_status: "unsupported"` in `revolution_300.json` and verified to reject cleanly without crashing.
- **Singularities & non-elementary integrals (Group 7.3–7.4)**:
  - Divergent poles (e.g., $\frac{1}{x}$ on $[-1, 1]$, $\tan(x)$ on $[0, \pi]$) raise `DomainError` via `_detect_singularities` + `_is_non_integrable_pole` + QUADPACK finite-value guard.
  - Non-elementary integrals fall back to `scipy.integrate.quad` after symbolic failure or `symbolic_timeout`.

## 4. Timeout Policy

- **Per-test hard timeout**: `5.0s` for standard test cases; `10.0s` for Group 4 (multi-root / transcendental auto-bounds) and Group 7 (singular / non-elementary integrals).
- Executed through a dedicated subprocess runner with hard process kill on timeout so no hung symbolic call can block the suite.
