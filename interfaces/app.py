"""Interactive Streamlit Web GUI for the Solid of Revolution Volume Calculator."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import streamlit as st
import sympy

# Ensure repository root is on sys.path when invoked via `streamlit run interfaces/app.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core import (  # noqa: E402
    CalculatorError,
    compute_volume,
    parse_latex_constant,
    parse_latex_expr,
    resolve_bounds,
)
from core.bounds import expr_to_float, is_exact_symbolic  # noqa: E402
from core.visualizer import create_2d_figure_plotly, create_3d_figure_plotly  # noqa: E402

PRESETS: dict[str, dict] = {
    "Polynomial Enclosed Area": {
        "f": "x",
        "g": "x^2",
        "bound_mode": "Auto-detect bounds from intersections",
        "a": "0",
        "b": "1",
    },
    "Trigonometric Arch": {
        "f": r"\sin(x)",
        "g": "0",
        "bound_mode": "Specify manual bounds [a, b]",
        "a": "0",
        "b": r"\pi",
    },
    "Multiple Intersections": {
        "f": "x^3",
        "g": "x",
        "bound_mode": "Auto-detect bounds from intersections",
        "a": "-1",
        "b": "1",
    },
    "Transcendental Intersection": {
        "f": "e^x",
        "g": "2x + 2",
        "bound_mode": "Auto-detect bounds from intersections",
        "a": "-1",
        "b": "2",
    },
    "Axis-Crossing Region": {
        "f": "x",
        "g": "-1",
        "bound_mode": "Specify manual bounds [a, b]",
        "a": "0",
        "b": "2",
    },
    "Logarithmic Curve": {
        "f": r"\ln(x)",
        "g": "0",
        "bound_mode": "Specify manual bounds [a, b]",
        "a": "1",
        "b": "e",
    },
}

_CUSTOM_CSS = """
<style>
:root {
    --bg-page: #F7F8FA;
    --bg-sidebar: #EEF2F6;
    --bg-card: #FFFFFF;
    --border-subtle: #DCE3EC;
    --text-primary: #0F172A;
    --text-muted: #475569;
    --accent-teal: #0F766E;
    --accent-teal-hover: #115E59;
    --accent-teal-soft: #E6F4F1;
    --accent-terracotta: #C2410C;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
}

/* Big preset buttons in sidebar */
[data-testid="stSidebar"] .stButton > button,
.stButton > button {
    min-height: 3.1rem;
    padding: 0.7rem 1rem;
    font-size: 0.98rem;
    font-weight: 600;
    border-radius: 8px;
    background-color: var(--bg-card);
    border: 1px solid #CBD5E1;
    color: var(--text-primary);
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

[data-testid="stSidebar"] .stButton > button:hover,
.stButton > button:hover {
    background-color: var(--accent-teal-soft);
    border-color: var(--accent-teal);
    color: var(--accent-teal-hover);
}

[data-testid="stSidebar"] .stButton > button:focus-visible,
.stButton > button:focus-visible {
    outline: 2px solid var(--accent-teal);
    outline-offset: 2px;
}

/* Desmos-style monospace expression inputs */
[data-testid="stSidebar"] input[type="text"] {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.98rem;
}

.section-kicker {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.desmos-row-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
}

.desmos-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.35rem;
    height: 1.35rem;
    border-radius: 50%;
    font-size: 0.75rem;
    font-weight: 700;
    color: #FFFFFF;
}

.badge-f { background-color: var(--accent-teal); }
.badge-g { background-color: var(--accent-terracotta); }
.badge-bounds { background-color: #475569; }

.desmos-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-primary);
}

[data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
}
</style>
"""


def _init_session_state() -> None:
    defaults = PRESETS["Polynomial Enclosed Area"]
    for key, val in (
        ("f_input", defaults["f"]),
        ("g_input", defaults["g"]),
        ("bound_mode", defaults["bound_mode"]),
        ("a_input", defaults["a"]),
        ("b_input", defaults["b"]),
    ):
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["f_input"] = preset["f"]
    st.session_state["g_input"] = preset["g"]
    st.session_state["bound_mode"] = preset["bound_mode"]
    st.session_state["a_input"] = preset["a"]
    st.session_state["b_input"] = preset["b"]


def _format_interval_label(lo: sympy.Expr, hi: sympy.Expr) -> str:
    lo_s = f"{lo}" if is_exact_symbolic(lo) else f"{expr_to_float(lo):.5g}"
    hi_s = f"{hi}" if is_exact_symbolic(hi) else f"{expr_to_float(hi):.5g}"
    return f"[{lo_s}, {hi_s}]"


def main() -> None:
    st.set_page_config(
        page_title="Solid of Revolution Volume Calculator",
        page_icon="∫",
        layout="wide",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    st.title("Solid of Revolution Volume Calculator")
    st.caption("Enter LaTeX expressions for f(x) and g(x) — revolved around the x-axis (y = 0)")

    with st.sidebar:
        st.markdown('<div class="section-kicker">Expression List</div>', unsafe_allow_html=True)

        # Row 1: f(x) Desmos-style expression card
        f_expr = None
        with st.container(border=True):
            st.markdown(
                '<div class="desmos-row-header">'
                '<span class="desmos-badge badge-f">1</span>'
                '<span class="desmos-title">f(x) =</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            f_raw = st.text_input(
                "f(x)",
                key="f_input",
                label_visibility="collapsed",
                placeholder=r"e.g. \sin(x) or x^2",
            )
            try:
                f_expr, _ = parse_latex_expr(f_raw)
                st.latex(rf"f(x) = {sympy.latex(f_expr)}")
            except CalculatorError as exc:
                st.error(str(exc))

        # Row 2: g(x) Desmos-style expression card
        g_expr = None
        with st.container(border=True):
            st.markdown(
                '<div class="desmos-row-header">'
                '<span class="desmos-badge badge-g">2</span>'
                '<span class="desmos-title">g(x) =</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            g_raw = st.text_input(
                "g(x)",
                key="g_input",
                label_visibility="collapsed",
                placeholder=r"e.g. 0 or \sqrt{x}",
            )
            try:
                g_expr, _ = parse_latex_expr(g_raw)
                st.latex(rf"g(x) = {sympy.latex(g_expr)}")
            except CalculatorError as exc:
                st.error(str(exc))

        # Row 3: Bounds card
        a_expr = None
        b_expr = None
        search_min, search_max = -50.0, 50.0
        with st.container(border=True):
            st.markdown(
                '<div class="desmos-row-header">'
                '<span class="desmos-badge badge-bounds">3</span>'
                '<span class="desmos-title">Domain / Bounds</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            bound_mode = st.radio(
                "Bound Resolution",
                options=[
                    "Auto-detect bounds from intersections",
                    "Specify manual bounds [a, b]",
                ],
                key="bound_mode",
                label_visibility="collapsed",
            )
            if bound_mode == "Specify manual bounds [a, b]":
                col_a, col_b = st.columns(2)
                with col_a:
                    a_raw = st.text_input("Lower a", key="a_input", placeholder="0")
                with col_b:
                    b_raw = st.text_input("Upper b", key="b_input", placeholder=r"\pi")
                try:
                    a_expr = parse_latex_constant(a_raw)
                    b_expr = parse_latex_constant(b_raw)
                    st.latex(rf"{sympy.latex(a_expr)} \le x \le {sympy.latex(b_expr)}")
                except CalculatorError as exc:
                    st.error(str(exc))
            else:
                with st.expander("Search Window", expanded=False):
                    c1, c2 = st.columns(2)
                    with c1:
                        search_min = st.number_input("Min", value=-50.0, step=10.0)
                    with c2:
                        search_max = st.number_input("Max", value=50.0, step=10.0)

        st.divider()
        st.markdown('<div class="section-kicker">Preset Examples</div>', unsafe_allow_html=True)
        for idx, name in enumerate(PRESETS):
            st.button(
                name,
                key=f"preset_{idx}",
                on_click=_apply_preset,
                args=(name,),
                width="stretch",
            )

    # Stop early if any sidebar input failed validation
    if f_expr is None or g_expr is None:
        st.info("Fix the input error(s) in the sidebar to compute the volume.")
        return
    if bound_mode == "Specify manual bounds [a, b]" and (a_expr is None or b_expr is None):
        st.info("Enter valid constant bounds for a and b.")
        return

    # Resolve bounds first so multi-intersection cases can expose a region selector
    try:
        bounds = resolve_bounds(
            f=f_expr,
            g=g_expr,
            a=a_expr if bound_mode == "Specify manual bounds [a, b]" else None,
            b=b_expr if bound_mode == "Specify manual bounds [a, b]" else None,
            search_range=(float(search_min), float(search_max)),
        )
    except CalculatorError as exc:
        st.error(str(exc))
        return

    # Optional sub-interval picker when >= 3 roots enclose multiple regions
    if bounds.mode == "auto" and len(bounds.intervals) > 1:
        options = ["All enclosed regions (sum)"] + [
            f"Region {i + 1}: {_format_interval_label(lo, hi)}"
            for i, (lo, hi) in enumerate(bounds.intervals)
        ]
        selected_label = st.selectbox(
            f"Detected {len(bounds.all_roots)} intersections forming {len(bounds.intervals)} enclosed regions:",
            options=options,
            index=0,
        )
        if selected_label != options[0]:
            chosen_idx = options.index(selected_label) - 1
            bounds = resolve_bounds(
                f=f_expr,
                g=g_expr,
                a=None,
                b=None,
                search_range=(float(search_min), float(search_max)),
                interval_index=chosen_idx,
            )

    # Compute volume around the x-axis (y = 0)
    try:
        result = compute_volume(
            f=f_expr,
            g=g_expr,
            bounds=bounds,
            axis_type="horizontal",
            axis_val=sympy.Integer(0),
        )
    except CalculatorError as exc:
        st.error(str(exc))
        return

    # Display warnings prominently above results
    for warning in result.warnings:
        st.warning(warning)

    # Row 1: Equal-height Key Results (3 uniform white bordered cards)
    m1, m2, m3 = st.columns([1.2, 1.1, 1.0], gap="medium")
    with m1:
        with st.container(border=True, height=155):
            st.markdown('<div class="section-kicker">Exact Symbolic Volume</div>', unsafe_allow_html=True)
            if result.exact_volume_latex is not None:
                st.latex(rf"V = {result.exact_volume_latex}")
            else:
                st.caption("Computed numerically (quadrature fallback)")
    with m2:
        with st.container(border=True, height=155):
            st.markdown('<div class="section-kicker">Decimal Volume</div>', unsafe_allow_html=True)
            st.metric(
                label="Decimal Volume",
                value=f"{result.numeric_volume:.8f}",
                label_visibility="collapsed",
            )
            sub_txt = (
                f"Quadrature ± {result.numeric_error:.2e}"
                if result.used_numerical_fallback
                else "Exact evaluation"
            )
            st.caption(sub_txt)
    with m3:
        with st.container(border=True, height=155):
            st.markdown('<div class="section-kicker">Method & Region</div>', unsafe_allow_html=True)
            methods = ", ".join(dict.fromkeys(s.method.capitalize() for s in result.sub_intervals))
            intervals_txt = ", ".join(
                _format_interval_label(lo, hi) for lo, hi in result.bounds.selected_intervals
            )
            st.metric(
                label="Method",
                value=methods,
                label_visibility="collapsed",
            )
            st.caption(f"Interval(s): {intervals_txt}")

    # Row 2: Visual Studio (2D Cross-Section & 3D Solid of Revolution side-by-side)
    col_2d, col_3d = st.columns([1.0, 1.3], gap="medium")
    with col_2d:
        with st.container(border=True):
            fig_2d = create_2d_figure_plotly(result)
            st.plotly_chart(fig_2d, width="stretch")
    with col_3d:
        with st.container(border=True):
            fig_3d = create_3d_figure_plotly(
                result,
                theta_max=math.radians(270),
                opacity=1.0,
            )
            st.plotly_chart(fig_3d, width="stretch")

    # Row 3: Mathematical Derivation Card
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Integral Setup</div>', unsafe_allow_html=True)
        st.latex(rf"V = {result.total_integral_latex}")

        with st.expander(f"Sub-interval Breakdown ({len(result.sub_intervals)} piece(s))", expanded=False):
            for idx, sub in enumerate(result.sub_intervals, start=1):
                label = f"**Piece {idx}** — `[{sub.start_float:.6g}, {sub.end_float:.6g}]` · Method: **{sub.method}**"
                if sub.axis_crossing:
                    label += " · *(axis-crossing outer envelope)*"
                st.markdown(label)
                if sub.exact_volume_latex is not None:
                    st.latex(
                        rf"V_{idx} = {sub.integral_latex} = {sub.exact_volume_latex} \approx {sub.numeric_volume:.8f}"
                    )
                else:
                    st.latex(
                        rf"V_{idx} = {sub.integral_latex} \approx {sub.numeric_volume:.8f} \pm {sub.numeric_error:.2e}"
                    )


if __name__ == "__main__":
    main()
