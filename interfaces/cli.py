"""Command-line interface (flag mode + interactive loop) for Solid of Revolution Calculator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure repository root is on sys.path when invoked as `python interfaces/cli.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core import (  # noqa: E402
    CalculatorError,
    VolumeResult,
    calculate_solid_volume,
    compute_volume,
    parse_axis,
    parse_latex_constant,
    parse_latex_expr,
    resolve_bounds,
)
from core.bounds import expr_to_float, is_exact_symbolic  # noqa: E402
from core.visualizer import export_matplotlib_plots  # noqa: E402


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


def _parse_search_range(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("Search range must be formatted as 'min,max' (e.g., '-50,50').")
    lo, hi = float(parts[0]), float(parts[1])
    if lo >= hi:
        raise ValueError("Search range minimum must be strictly less than maximum.")
    return lo, hi


def _fmt_bound(expr) -> str:
    if is_exact_symbolic(expr):
        return f"{expr} ({expr_to_float(expr):.6g})"
    return f"{expr_to_float(expr):.8g}"


def _result_to_dict(result: VolumeResult) -> dict:
    return {
        "f_latex": result.f_latex,
        "g_latex": result.g_latex,
        "axis_type": result.axis_type,
        "axis_label": result.axis_label,
        "bound_mode": result.bounds.mode,
        "intervals": [
            [expr_to_float(lo), expr_to_float(hi)]
            for lo, hi in result.bounds.selected_intervals
        ],
        "split_points": [expr_to_float(p) for p in result.split_points],
        "integral_latex": result.total_integral_latex,
        "exact_volume_latex": result.exact_volume_latex,
        "exact_volume_str": str(result.exact_volume) if result.exact_volume is not None else None,
        "numeric_volume": result.numeric_volume,
        "numeric_error": result.numeric_error,
        "used_numerical_fallback": result.used_numerical_fallback,
        "warnings": result.warnings,
    }


def _print_result(result: VolumeResult) -> None:
    print("\n" + "=" * 68)
    print("  Solid of Revolution Volume Result")
    print("=" * 68)
    print(f"  f(x)            : {result.f_latex}")
    print(f"  g(x)            : {result.g_latex}")
    print(f"  Axis            : {result.axis_label} ({result.axis_type})")
    print(f"  Bound Mode      : {result.bounds.mode}")

    interval_strs = [
        f"[{_fmt_bound(lo)}, {_fmt_bound(hi)}]"
        for lo, hi in result.bounds.selected_intervals
    ]
    print(f"  Interval(s)     : {', '.join(interval_strs)}")

    methods = ", ".join(dict.fromkeys(s.method for s in result.sub_intervals))
    print(f"  Method(s)       : {methods}")
    print(f"  Integral (LaTeX): V = {result.total_integral_latex}")

    if result.exact_volume is not None:
        print(f"  Exact Volume    : {result.exact_volume}   (LaTeX: {result.exact_volume_latex})")
    else:
        print("  Exact Volume    : N/A (computed numerically)")

    if result.used_numerical_fallback:
        print(f"  Numeric Volume  : {result.numeric_volume:.10f}  (± {result.numeric_error:.2e})")
    else:
        print(f"  Numeric Volume  : {result.numeric_volume:.10f}")

    if result.warnings:
        print("\n  Warnings:")
        for w in result.warnings:
            print(f"    [!] {w}")
    print("=" * 68 + "\n")


def _run_interactive(search_range: tuple[float, float], timeout: float) -> int:
    print("Solid of Revolution Volume Calculator (Interactive Mode)")
    print("Enter LaTeX expressions (e.g., x^2, \\sqrt{x}, \\sin(x)). Press Ctrl+C or type 'q' to exit.\n")

    while True:
        try:
            raw_f = input("f(x) (LaTeX): ").strip()
            if raw_f.lower() in ("q", "quit", "exit"):
                return 0
            raw_g = input("g(x) (LaTeX): ").strip()
            if raw_g.lower() in ("q", "quit", "exit"):
                return 0
            raw_a = input("Lower bound a (press Enter to auto-detect): ").strip()
            raw_b = input("Upper bound b (press Enter to auto-detect): ").strip()
            raw_axis = input("Axis of revolution [default y=0]: ").strip() or "y=0"
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        try:
            f_expr, _ = parse_latex_expr(raw_f)
            g_expr, _ = parse_latex_expr(raw_g)
            a_expr = parse_latex_constant(raw_a) if raw_a else None
            b_expr = parse_latex_constant(raw_b) if raw_b else None
            axis_type, axis_val = parse_axis(raw_axis)

            bounds = resolve_bounds(
                f_expr,
                g_expr,
                a=a_expr,
                b=b_expr,
                search_range=search_range,
                timeout=timeout,
            )

            # Allow user to choose a single sub-interval when >= 3 intersections exist
            if bounds.mode == "auto" and len(bounds.intervals) > 1:
                print(f"\nDetected {len(bounds.all_roots)} real intersections ({len(bounds.intervals)} enclosed regions):")
                for idx, (lo, hi) in enumerate(bounds.intervals, start=1):
                    print(f"  {idx}. [{_fmt_bound(lo)}, {_fmt_bound(hi)}]")
                choice = input("Select region number (press Enter to sum ALL): ").strip()
                if choice:
                    chosen_idx = int(choice) - 1
                    bounds = resolve_bounds(
                        f_expr,
                        g_expr,
                        a=None,
                        b=None,
                        search_range=search_range,
                        interval_index=chosen_idx,
                        timeout=timeout,
                    )

            result = compute_volume(
                f_expr,
                g_expr,
                bounds,
                axis_type=axis_type,
                axis_val=axis_val,
                symbolic_timeout=timeout,
            )
            _print_result(result)
        except (CalculatorError, ValueError) as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)

        try:
            again = input("Calculate another? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if again not in ("y", "yes"):
            return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute the volume of a solid of revolution between two LaTeX functions f(x) and g(x)."
    )
    parser.add_argument("--f", dest="f_latex", help="LaTeX expression for f(x) (e.g. 'x^2')")
    parser.add_argument("--g", dest="g_latex", help="LaTeX expression for g(x) (e.g. '\\sqrt{x}')")
    parser.add_argument("--a", dest="a_latex", default=None, help="Optional lower bound in LaTeX (e.g. '0')")
    parser.add_argument("--b", dest="b_latex", default=None, help="Optional upper bound in LaTeX (e.g. '\\pi')")
    parser.add_argument(
        "--axis",
        default="y=0",
        help="Axis of revolution: 'y=c', 'x=c', 'x-axis', or 'y-axis' (default: 'y=0')",
    )
    parser.add_argument(
        "--search-range",
        default="-50,50",
        help="Numerical root-finding window 'min,max' when auto-detecting bounds (default: '-50,50')",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Optional 0-based sub-interval index to evaluate when >= 3 intersections exist",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=4.0,
        help="Symbolic integration/root-finding timeout in seconds (default: 4.0)",
    )
    parser.add_argument(
        "--save-plot",
        default=None,
        help="Optional file path to export a 2D/3D Matplotlib PNG summary plot",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON instead of formatted terminal text",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        search_range = _parse_search_range(args.search_range)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # Interactive mode when neither --f nor --g is supplied
    if args.f_latex is None and args.g_latex is None:
        return _run_interactive(search_range=search_range, timeout=args.timeout)

    if args.f_latex is None or args.g_latex is None:
        print("Error: Both --f and --g must be provided in flag mode.", file=sys.stderr)
        return 2

    try:
        result = calculate_solid_volume(
            f_latex=args.f_latex,
            g_latex=args.g_latex,
            a_latex=args.a_latex,
            b_latex=args.b_latex,
            axis=args.axis,
            search_range=search_range,
            interval_index=args.interval,
            symbolic_timeout=args.timeout,
        )
    except CalculatorError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.save_plot:
        out_path = export_matplotlib_plots(result, args.save_plot)
        if not args.json:
            print(f"Saved plot to: {out_path}")

    if args.json:
        print(json.dumps(_result_to_dict(result), indent=2))
    else:
        _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
