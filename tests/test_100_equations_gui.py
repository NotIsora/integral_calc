"""100-equation Streamlit GUI verification via streamlit.testing.v1.AppTest."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import calculate_solid_volume
from tests.equation_corpus import EQUATION_CORPUS, EquationCase

APP_PATH = str(Path(__file__).resolve().parent.parent / "interfaces" / "app.py")


@pytest.mark.parametrize("case", EQUATION_CORPUS, ids=lambda c: c.case_id)
def test_equation_streamlit_gui(case: EquationCase):
    at = AppTest.from_file(APP_PATH, default_timeout=25)

    is_manual = case.a_latex is not None and case.b_latex is not None

    at.session_state["f_input"] = case.f_latex
    at.session_state["g_input"] = case.g_latex
    at.session_state["bound_mode"] = (
        "Specify manual bounds [a, b]" if is_manual else "Auto-detect bounds from intersections"
    )
    at.session_state["a_input"] = case.a_latex if is_manual else "0"
    at.session_state["b_input"] = case.b_latex if is_manual else "1"

    at.run()

    # The GUI must NEVER crash with an unhandled exception
    assert not at.exception, f"Unhandled Streamlit exception for {case.case_id}: {at.exception}"

    if case.expected_error is not None:
        assert len(at.error) >= 1, f"Expected an inline st.error for {case.case_id}, got none."
        return

    assert len(at.error) == 0, f"Unexpected st.error for {case.case_id}: {[e.value for e in at.error]}"
    assert len(at.metric) >= 2, f"Expected volume & method metrics for {case.case_id}"
    assert len(at.latex) >= 4, f"Expected live LaTeX previews & integral setup for {case.case_id}"

    # Verify displayed decimal volume matches the core Python engine (GUI revolves around y=0)
    engine_res = calculate_solid_volume(
        f_latex=case.f_latex,
        g_latex=case.g_latex,
        a_latex=case.a_latex,
        b_latex=case.b_latex,
        axis="y=0",
        search_range=case.search_range,
        symbolic_timeout=3.0,
    )
    displayed_val = float(at.metric[0].value)
    assert math.isfinite(displayed_val)
    assert displayed_val == pytest.approx(engine_res.numeric_volume, rel=1e-4, abs=1e-5)

    if case.expect_warning_substr is not None:
        assert any(
            case.expect_warning_substr.lower() in w.value.lower() for w in at.warning
        ), f"Expected GUI st.warning containing {case.expect_warning_substr!r}, got {[w.value for w in at.warning]}"


def test_gui_all_presets_and_controls():
    """Verify only the 6 preset buttons exist (no keypad, 3D sliders, or axis controls)."""
    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception
    assert len(at.button) == 6
    assert len(at.slider) == 0
    assert all(sb.label != "Axis Type" for sb in at.selectbox)

    # Click each of the 6 preset buttons
    for idx in range(6):
        at.button(key=f"preset_{idx}").click().run()
        assert not at.exception, f"Preset button {idx} raised exception: {at.exception}"
        assert len(at.error) == 0, f"Preset button {idx} produced error: {[e.value for e in at.error]}"
        assert len(at.metric) >= 2
