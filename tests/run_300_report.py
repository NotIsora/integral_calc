"""Generate tests/TEST_REPORT.md with timing stats and root-cause failure classification."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path

REPORT_PATH = Path(__file__).resolve().parent / "TEST_REPORT.md"


def classify_root_cause(case: dict, res: dict, reason: str) -> str:
    cat = case["category"]
    status = res.get("status")
    exc_type = res.get("exc_type", "")
    msg = (res.get("exc_msg", "") + " " + reason).lower()

    if status == "timeout" or "symbolic integration" in msg or "antiderivative" in msg or "quad" in msg:
        return "INTEGRATION_TIMEOUT_OR_FAIL"
    if case["expected_status"] in ("error", "unsupported", "divergent"):
        return "VALIDATION_MISSING"
    if exc_type == "LatexParseError" or cat.startswith("8."):
        return "PARSER_ERROR"
    if case["bound_mode"] == "auto" or exc_type == "InsufficientIntersectionsError" or cat.startswith("4."):
        if "numeric mismatch" in msg or exc_type in ("InsufficientIntersectionsError", "BoundResolutionError"):
            return "ROOT_FINDING_ERROR"
    if cat.startswith("5.") or case["expected_status"] == "warning_self_intersect":
        return "SELF_INTERSECTION_BUG"
    if cat.startswith("3.") or cat.startswith("2."):
        return "AXIS_RADIUS_ERROR"
    if "numeric mismatch" in msg or "symbolic mismatch" in msg:
        return "MISSING_ABS_OR_SPLIT"
    return "INTEGRATION_TIMEOUT_OR_FAIL"


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil((p / 100.0) * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def write_test_report(
    records: list[tuple[dict, dict, bool, str]],
    total_wall: float,
    output_path: Path = REPORT_PATH,
) -> Path:
    """Write ``tests/TEST_REPORT.md`` from collected ``(case, res, passed, reason)`` tuples."""
    group_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0, "times": []})
    all_times: list[float] = []
    failures: list[dict] = []
    root_causes: dict[str, int] = defaultdict(int)

    for case, res, passed, reason in records:
        elapsed = float(res.get("elapsed", 0.0))
        group_key = f"Group {case['id'].split('_')[0][1:]}"

        group_stats[group_key]["total"] += 1
        group_stats[group_key]["times"].append(elapsed)
        all_times.append(elapsed)

        if passed:
            group_stats[group_key]["passed"] += 1
        else:
            group_stats[group_key]["failed"] += 1
            rc = classify_root_cause(case, res, reason)
            root_causes[rc] += 1
            failures.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "f": case["f_latex"],
                    "g": case["g_latex"],
                    "bounds": "auto" if case["bound_mode"] == "auto" else f"[{case['a']}, {case['b']}]",
                    "axis": case["axis"],
                    "root_cause": rc,
                    "reason": reason,
                }
            )

    all_times.sort()
    total_cases = len(records)
    total_passed = total_cases - len(failures)
    total_failed = len(failures)

    lines: list[str] = [
        "# Comprehensive 320-Test-Case Verification Report (`TEST_REPORT.md`)",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total Test Cases Executed:** {total_cases}",
        f"- **Passed:** {total_passed} ({100.0 * total_passed / max(1, total_cases):.1f}%)",
        f"- **Failed:** {total_failed} ({100.0 * total_failed / max(1, total_cases):.1f}%)",
        f"- **Total Execution Wall Time:** {total_wall:.2f}s",
        f"- **Per-Case Latency:** Mean = {sum(all_times) / max(1, len(all_times)):.3f}s | "
        f"p95 = {_percentile(all_times, 95):.3f}s | Max = {(all_times[-1] if all_times else 0.0):.3f}s",
        "",
        "## 2. Pass/Fail Breakdown by Group (Groups 1–9)",
        "",
        "| Group | Total | Passed | Failed | Pass Rate | Mean (s) | p95 (s) | Max (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for grp in sorted(group_stats.keys(), key=lambda g: int(g.split()[1])):
        st = group_stats[grp]
        ts = sorted(st["times"])
        rate = 100.0 * st["passed"] / st["total"]
        lines.append(
            f"| {grp} | {st['total']} | {st['passed']} | {st['failed']} | {rate:.1f}% | "
            f"{sum(ts) / len(ts):.3f} | {_percentile(ts, 95):.3f} | {ts[-1]:.3f} |"
        )

    lines.extend(["", "## 3. Root-Cause Classification of Failures", ""])
    if not failures:
        lines.append("All test cases passed with zero failures.")
    else:
        lines.extend(
            [
                "| Root Cause Code | Count | Priority |",
                "| :--- | :---: | :---: |",
            ]
        )
        for rc, cnt in sorted(root_causes.items(), key=lambda kv: -kv[1]):
            prio = (
                "P0 (Critical)"
                if rc in ("VALIDATION_MISSING", "SELF_INTERSECTION_BUG", "AXIS_RADIUS_ERROR")
                else "P1 (High)"
            )
            lines.append(f"| `{rc}` | {cnt} | {prio} |")

        lines.extend(
            [
                "",
                "## 4. Detailed Failing Cases (Expected vs Actual)",
                "",
                "| ID | Category | `f(x)` | `g(x)` | Bounds | Axis | Root Cause | Diff / Failure Detail |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for f_item in failures:
            reason_clean = f_item["reason"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{f_item['id']}` | `{f_item['category']}` | `{f_item['f']}` | `{f_item['g']}` | "
                f"`{f_item['bounds']}` | `{f_item['axis']}` | `{f_item['root_cause']}` | {reason_clean} |"
            )

        lines.extend(["", "## 5. Prioritized Patch Recommendations for Next Iteration", ""])
        if root_causes.get("VALIDATION_MISSING"):
            lines.append("- **P0 (`VALIDATION_MISSING`)**: Enforce explicit rejection for invalid domains, poles, or degenerate inputs.")
        if root_causes.get("SELF_INTERSECTION_BUG"):
            lines.append("- **P0 (`SELF_INTERSECTION_BUG`)**: Inspect self-intersection warnings and union-volume handling in `core/integrator.py`.")
        if root_causes.get("AXIS_RADIUS_ERROR"):
            lines.append("- **P0 (`AXIS_RADIUS_ERROR`)**: Inspect radius formulas for negative domains or shifted parallel axes.")
        if root_causes.get("PARSER_ERROR"):
            lines.append("- **P1 (`PARSER_ERROR`)**: Review LaTeX syntax variants failing in `core/parser.py` (e.g., nested brackets, implicit multiplication, or function exponent forms).")
        if root_causes.get("ROOT_FINDING_ERROR"):
            lines.append("- **P1 (`ROOT_FINDING_ERROR`)**: Review `core/bounds.py` root discovery on tangent/multi-root or transcendental cases.")
        if root_causes.get("MISSING_ABS_OR_SPLIT"):
            lines.append("- **P1 (`MISSING_ABS_OR_SPLIT`)**: Inspect sub-interval splitting and sign checks in `core/integrator.py`.")
        if root_causes.get("INTEGRATION_TIMEOUT_OR_FAIL"):
            lines.append("- **P1 (`INTEGRATION_TIMEOUT_OR_FAIL`)**: Improve symbolic timeout fallback / integrable endpoint singularity handling in `core/integrator.py`.")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    from tests._case_runner import TimedCaseRunner
    from tests.test_revolution_300 import CASES, evaluate_case_outcome

    runner = TimedCaseRunner()
    records: list[tuple[dict, dict, bool, str]] = []
    t_start = time.perf_counter()
    try:
        for case in CASES:
            res = runner.run_case(case)
            passed, reason = evaluate_case_outcome(case, res)
            records.append((case, res, passed, reason))
    finally:
        runner.close()
    wall = time.perf_counter() - t_start
    out = write_test_report(records, wall)
    passed_cnt = sum(1 for _, _, p, _ in records if p)
    print(f"Wrote {out}: {passed_cnt}/{len(records)} passed in {wall:.2f}s")


if __name__ == "__main__":
    main()
