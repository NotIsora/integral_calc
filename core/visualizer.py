"""2D cross-section and 3D solid of revolution visualizations (Plotly & Matplotlib)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from core.bounds import expr_to_float, make_real_evaluators
from core.integrator import VolumeResult


def _interval_span(result: VolumeResult) -> tuple[float, float]:
    starts = [s.start_float for s in result.sub_intervals]
    ends = [s.end_float for s in result.sub_intervals]
    return min(starts), max(ends)


def create_2d_figure_plotly(result: VolumeResult, n_points: int = 400) -> go.Figure:
    """Create an interactive 2D Plotly chart showing f(x), g(x), shaded region, and axis."""
    _, f_arr = make_real_evaluators(result.f_expr)
    _, g_arr = make_real_evaluators(result.g_expr)
    c_f = expr_to_float(result.axis_val)

    x_min, x_max = _interval_span(result)
    span = max(x_max - x_min, 1e-3)
    pad = 0.2 * span
    x_plot_lo, x_plot_hi = x_min - pad, x_max + pad

    # Lock y-range to the enclosed region + axis so out-of-interval spikes never squash the chart
    xs_in = np.linspace(x_min, x_max, 240)
    yf_in = f_arr(xs_in)
    yg_in = g_arr(xs_in)
    fin_vals = [c_f] if result.axis_type == "horizontal" else []
    for arr in (yf_in, yg_in):
        mask = np.isfinite(arr)
        if np.any(mask):
            fin_vals.extend([float(np.min(arr[mask])), float(np.max(arr[mask]))])
    y_data_min = min(fin_vals) if fin_vals else -1.0
    y_data_max = max(fin_vals) if fin_vals else 1.0
    y_span = max(y_data_max - y_data_min, 0.8)
    y_pad = 0.18 * y_span
    y_lo, y_hi = y_data_min - y_pad, y_data_max + y_pad

    xs_full = np.linspace(x_plot_lo, x_plot_hi, n_points)
    yf_full = f_arr(xs_full)
    yg_full = g_arr(xs_full)
    yf_full = np.where((yf_full >= y_lo - 2.0 * y_span) & (yf_full <= y_hi + 2.0 * y_span), yf_full, np.nan)
    yg_full = np.where((yg_full >= y_lo - 2.0 * y_span) & (yg_full <= y_hi + 2.0 * y_span), yg_full, np.nan)

    fig = go.Figure()

    # Shade each atomic non-crossing sub-interval separately to avoid bowtie self-crossings
    for idx, sub in enumerate(result.sub_intervals):
        xs_reg = np.linspace(sub.start_float, sub.end_float, 140)
        yf_reg = f_arr(xs_reg)
        yg_reg = g_arr(xs_reg)
        valid = np.isfinite(yf_reg) & np.isfinite(yg_reg)
        if np.any(valid):
            xv = xs_reg[valid]
            yfv = yf_reg[valid]
            ygv = yg_reg[valid]
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([xv, xv[::-1]]),
                    y=np.concatenate([yfv, ygv[::-1]]),
                    fill="toself",
                    fillcolor="rgba(15, 118, 110, 0.18)",
                    line=dict(color="rgba(15, 118, 110, 0.0)"),
                    name="Enclosed Region" if idx == 0 else None,
                    showlegend=(idx == 0),
                    hoverinfo="skip",
                )
            )

    # Function curves
    fig.add_trace(
        go.Scatter(
            x=xs_full,
            y=yf_full,
            mode="lines",
            name="f(x)",
            line=dict(color="#0F766E", width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs_full,
            y=yg_full,
            mode="lines",
            name="g(x)",
            line=dict(color="#C2410C", width=2.8),
        )
    )

    # Axis of revolution line as a legend trace (no floating text collision)
    if result.axis_type == "horizontal":
        fig.add_trace(
            go.Scatter(
                x=[x_plot_lo, x_plot_hi],
                y=[c_f, c_f],
                mode="lines",
                name=f"Axis (y = {c_f:g})",
                line=dict(color="#B91C1C", width=2, dash="dash"),
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[c_f, c_f],
                y=[y_lo, y_hi],
                mode="lines",
                name=f"Axis (x = {c_f:g})",
                line=dict(color="#B91C1C", width=2, dash="dash"),
            )
        )

    # Mark intersection / bound points
    f_scalar, _ = make_real_evaluators(result.f_expr)
    pts_x: list[float] = []
    pts_y: list[float] = []
    for root in result.bounds.all_roots:
        rx = expr_to_float(root)
        ry = f_scalar(rx)
        if np.isfinite(ry):
            pts_x.append(rx)
            pts_y.append(ry)
    if pts_x:
        fig.add_trace(
            go.Scatter(
                x=pts_x,
                y=pts_y,
                mode="markers",
                name="Intersections",
                marker=dict(color="#0F172A", size=8, symbol="circle", line=dict(color="#FFFFFF", width=1.5)),
            )
        )

    fig.update_layout(
        title=dict(text="2D Cross-Section & Enclosed Region", x=0.0, xanchor="left"),
        xaxis_title="x",
        yaxis_title="y",
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        xaxis=dict(range=[x_plot_lo, x_plot_hi], gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        yaxis=dict(range=[y_lo, y_hi], gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        hovermode="x unified",
        height=500,
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=48, r=24, t=52, b=92),
    )
    return fig


def create_3d_figure_plotly(
    result: VolumeResult,
    n_x: int = 75,
    n_theta: int = 60,
    theta_max: float = 1.5 * np.pi,
    opacity: float = 1.0,
) -> go.Figure:
    """Create an interactive 3D Plotly surface mesh of the solid of revolution."""
    _, f_arr = make_real_evaluators(result.f_expr)
    _, g_arr = make_real_evaluators(result.g_expr)
    f_scalar, _ = make_real_evaluators(result.f_expr)
    g_scalar, _ = make_real_evaluators(result.g_expr)

    c_f = expr_to_float(result.axis_val)
    is_cutaway = float(theta_max) < (2.0 * np.pi - 1e-4)
    if is_cutaway:
        # Open the front-top-right (+y, +z) quadrant directly toward the camera
        theta_start = 2.0 * np.pi - float(theta_max)
        theta_end = 2.0 * np.pi
    else:
        theta_start = 0.0
        theta_end = 2.0 * np.pi
    theta = np.linspace(theta_start, theta_end, n_theta)

    surface_lighting = dict(ambient=0.68, diffuse=0.82, specular=0.22, roughness=0.55, fresnel=0.15)
    x_contours = dict(x=dict(show=True, color="rgba(15, 23, 42, 0.16)", width=1))
    f_colorscale = [[0.0, "#2DD4BF"], [0.5, "#0F766E"], [1.0, "#115E59"]]
    g_colorscale = [[0.0, "#FDBA74"], [0.5, "#EA580C"], [1.0, "#9A3412"]]
    wall_colorscale = [[0.0, "#5EEAD4"], [1.0, "#14B8A6"]]
    cap_colorscale = [[0.0, "#CBD5E1"], [1.0, "#64748B"]]
    fig = go.Figure()

    max_abs_radius = 0.0
    max_abs_dx = 0.0

    for idx, (lo_expr, hi_expr) in enumerate(result.bounds.selected_intervals):
        lo_f, hi_f = expr_to_float(lo_expr), expr_to_float(hi_expr)
        xs = np.linspace(lo_f, hi_f, n_x)
        yf = f_arr(xs)
        yg = g_arr(xs)

        X_grid, T_grid = np.meshgrid(xs, theta)

        if result.axis_type == "horizontal":
            rf_1d = yf - c_f
            rg_1d = yg - c_f
            max_rad_f = float(np.nanmax(np.abs(rf_1d))) if np.any(np.isfinite(rf_1d)) else 0.0
            max_rad_g = float(np.nanmax(np.abs(rg_1d))) if np.any(np.isfinite(rg_1d)) else 0.0
            max_abs_radius = max(max_abs_radius, max_rad_f, max_rad_g)

            if max_rad_f > 1e-6:
                Rf = np.broadcast_to(rf_1d, X_grid.shape)
                fig.add_trace(
                    go.Surface(
                        x=X_grid,
                        y=c_f + Rf * np.cos(T_grid),
                        z=Rf * np.sin(T_grid),
                        colorscale=f_colorscale,
                        showscale=False,
                        opacity=opacity,
                        lighting=surface_lighting,
                        contours=x_contours,
                        name="f(x) surface" if idx == 0 else None,
                        hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra>f(x)</extra>",
                    )
                )

            if max_rad_g > 1e-6:
                Rg = np.broadcast_to(rg_1d, X_grid.shape)
                fig.add_trace(
                    go.Surface(
                        x=X_grid,
                        y=c_f + Rg * np.cos(T_grid),
                        z=Rg * np.sin(T_grid),
                        colorscale=g_colorscale,
                        showscale=False,
                        opacity=opacity,
                        lighting=surface_lighting,
                        contours=x_contours,
                        name="g(x) surface" if idx == 0 else None,
                        hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra>g(x)</extra>",
                    )
                )

            # Solid cutaway cross-section walls + edge outlines on the two cut planes
            if is_cutaway:
                u = np.linspace(0.0, 1.0, 18)
                X_wall = np.broadcast_to(xs, (len(u), len(xs)))
                R_wall = (1.0 - u[:, None]) * rg_1d[None, :] + u[:, None] * rf_1d[None, :]
                for t_cut in (theta_start, theta_end):
                    fig.add_trace(
                        go.Surface(
                            x=X_wall,
                            y=c_f + R_wall * np.cos(t_cut),
                            z=R_wall * np.sin(t_cut),
                            colorscale=wall_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )
                    for r_curve in (rf_1d, rg_1d):
                        fig.add_trace(
                            go.Scatter3d(
                                x=xs,
                                y=c_f + r_curve * np.cos(t_cut),
                                z=r_curve * np.sin(t_cut),
                                mode="lines",
                                line=dict(color="#0F172A", width=3),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )

            # End-caps at x = lo_f and x = hi_f when f(x) != g(x)
            for end_x in (lo_f, hi_f):
                r1 = f_scalar(end_x) - c_f
                r2 = g_scalar(end_x) - c_f
                if np.isfinite(r1) and np.isfinite(r2) and abs(r1 - r2) > 1e-6:
                    r_vals = np.linspace(r1, r2, 16)
                    R_cap, T_cap = np.meshgrid(r_vals, theta)
                    fig.add_trace(
                        go.Surface(
                            x=np.full_like(R_cap, end_x),
                            y=c_f + R_cap * np.cos(T_cap),
                            z=R_cap * np.sin(T_cap),
                            colorscale=cap_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )
        else:
            # Revolve around vertical axis x = c:
            R_grid = X_grid - c_f
            max_abs_dx = max(max_abs_dx, float(np.max(np.abs(xs - c_f))))
            Zf = np.broadcast_to(yf, X_grid.shape)
            Zg = np.broadcast_to(yg, X_grid.shape)

            fig.add_trace(
                go.Surface(
                    x=c_f + R_grid * np.cos(T_grid),
                    y=R_grid * np.sin(T_grid),
                    z=Zf,
                    colorscale=f_colorscale,
                    showscale=False,
                    opacity=opacity,
                    lighting=surface_lighting,
                    contours=x_contours,
                    name="f(x) surface" if idx == 0 else None,
                    hovertemplate="x=%{x:.3f}<br>depth=%{y:.3f}<br>y=%{z:.3f}<extra>f(x)</extra>",
                )
            )
            fig.add_trace(
                go.Surface(
                    x=c_f + R_grid * np.cos(T_grid),
                    y=R_grid * np.sin(T_grid),
                    z=Zg,
                    colorscale=g_colorscale,
                    showscale=False,
                    opacity=opacity,
                    lighting=surface_lighting,
                    contours=x_contours,
                    name="g(x) surface" if idx == 0 else None,
                    hovertemplate="x=%{x:.3f}<br>depth=%{y:.3f}<br>y=%{z:.3f}<extra>g(x)</extra>",
                )
            )

            if is_cutaway:
                u = np.linspace(0.0, 1.0, 18)
                r_1d = xs - c_f
                Z_wall = (1.0 - u[:, None]) * yg[None, :] + u[:, None] * yf[None, :]
                R_wall = np.broadcast_to(r_1d, Z_wall.shape)
                for t_cut in (theta_start, theta_end):
                    fig.add_trace(
                        go.Surface(
                            x=c_f + R_wall * np.cos(t_cut),
                            y=R_wall * np.sin(t_cut),
                            z=Z_wall,
                            colorscale=wall_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )
                    for z_curve in (yf, yg):
                        fig.add_trace(
                            go.Scatter3d(
                                x=c_f + r_1d * np.cos(t_cut),
                                y=r_1d * np.sin(t_cut),
                                z=z_curve,
                                mode="lines",
                                line=dict(color="#0F172A", width=3),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )

            # Cylindrical side-wall caps at x = lo_f and x = hi_f when f(x) != g(x)
            for end_x in (lo_f, hi_f):
                y1, y2 = f_scalar(end_x), g_scalar(end_x)
                r_end = end_x - c_f
                if np.isfinite(y1) and np.isfinite(y2) and abs(y1 - y2) > 1e-6 and abs(r_end) > 1e-6:
                    z_vals = np.linspace(y1, y2, 16)
                    Z_cap, T_cap = np.meshgrid(z_vals, theta)
                    fig.add_trace(
                        go.Surface(
                            x=c_f + r_end * np.cos(T_cap),
                            y=r_end * np.sin(T_cap),
                            z=Z_cap,
                            colorscale=cap_colorscale,
                            showscale=False,
                            opacity=1.0,
                            lighting=surface_lighting,
                            hoverinfo="skip",
                        )
                    )

    # Draw axis of revolution reference line + clamped circular aspect ratio
    x_min, x_max = _interval_span(result)
    span = max(x_max - x_min, 1e-3)
    default_camera = dict(eye=dict(x=1.55, y=1.65, z=1.2))
    axis_style = dict(backgroundcolor="#F8FAFC", gridcolor="#E2E8F0", showbackground=True)
    if result.axis_type == "horizontal":
        fig.add_trace(
            go.Scatter3d(
                x=[x_min - 0.15 * span, x_max + 0.15 * span],
                y=[c_f, c_f],
                z=[0.0, 0.0],
                mode="lines",
                line=dict(color="#B91C1C", width=5, dash="dash"),
                name=f"Axis y = {c_f:g}",
            )
        )
        d_rad = max(2.0 * max_abs_radius, 1e-3)
        rx = float(np.clip(span / d_rad, 0.55, 1.85))
        scene_cfg = dict(
            xaxis=dict(title="x", **axis_style),
            yaxis=dict(title="y", **axis_style),
            zaxis=dict(title="z", **axis_style),
            aspectmode="manual",
            aspectratio=dict(x=rx, y=1.0, z=1.0),
            camera=default_camera,
        )
    else:
        xs_sample = np.linspace(x_min, x_max, 50)
        ys_all = np.concatenate([f_arr(xs_sample), g_arr(xs_sample)])
        ys_fin = ys_all[np.isfinite(ys_all)]
        y_lo = float(np.min(ys_fin)) if ys_fin.size else -1.0
        y_hi = float(np.max(ys_fin)) if ys_fin.size else 1.0
        y_span = max(y_hi - y_lo, 1e-3)
        fig.add_trace(
            go.Scatter3d(
                x=[c_f, c_f],
                y=[0.0, 0.0],
                z=[y_lo - 0.15 * y_span, y_hi + 0.15 * y_span],
                mode="lines",
                line=dict(color="#B91C1C", width=5, dash="dash"),
                name=f"Axis x = {c_f:g}",
            )
        )
        dr = max(2.0 * max_abs_dx, 1e-3)
        rz = float(np.clip(y_span / dr, 0.55, 1.85))
        scene_cfg = dict(
            xaxis=dict(title="x", **axis_style),
            yaxis=dict(title="depth", **axis_style),
            zaxis=dict(title="y", **axis_style),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=rz),
            camera=default_camera,
        )

    fig.update_layout(
        title="3D Solid of Revolution",
        scene=scene_cfg,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        height=500,
        margin=dict(l=0, r=0, t=48, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=-0.02, xanchor="center", x=0.5),
    )
    return fig


def export_matplotlib_plots(result: VolumeResult, output_path: str | Path) -> Path:
    """Export a side-by-side 2D cross-section and 3D revolution image via Matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, f_arr = make_real_evaluators(result.f_expr)
    _, g_arr = make_real_evaluators(result.g_expr)
    c_f = expr_to_float(result.axis_val)
    x_min, x_max = _interval_span(result)
    span = max(x_max - x_min, 1e-3)
    pad = 0.2 * span

    fig = plt.figure(figsize=(12, 5), dpi=150)

    # Left subplot: 2D cross-section
    ax2d = fig.add_subplot(1, 2, 1)
    xs_full = np.linspace(x_min - pad, x_max + pad, 300)
    ax2d.plot(xs_full, f_arr(xs_full), color="#2563eb", lw=2, label="f(x)")
    ax2d.plot(xs_full, g_arr(xs_full), color="#ea580c", lw=2, label="g(x)")
    for lo_expr, hi_expr in result.bounds.selected_intervals:
        xs_reg = np.linspace(expr_to_float(lo_expr), expr_to_float(hi_expr), 200)
        ax2d.fill_between(xs_reg, f_arr(xs_reg), g_arr(xs_reg), color="#3b82f6", alpha=0.25)
    if result.axis_type == "horizontal":
        ax2d.axhline(c_f, color="#dc2626", ls="--", lw=1.5, label=f"y = {c_f:g}")
    else:
        ax2d.axvline(c_f, color="#dc2626", ls="--", lw=1.5, label=f"x = {c_f:g}")
    ax2d.set_title("2D Cross-Section")
    ax2d.set_xlabel("x")
    ax2d.set_ylabel("y")
    ax2d.grid(True, alpha=0.3)
    ax2d.legend()

    # Right subplot: 3D solid
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    theta = np.linspace(0.0, 2.0 * np.pi, 48)
    for lo_expr, hi_expr in result.bounds.selected_intervals:
        xs = np.linspace(expr_to_float(lo_expr), expr_to_float(hi_expr), 50)
        X_grid, T_grid = np.meshgrid(xs, theta)
        yf, yg = f_arr(xs), g_arr(xs)
        if result.axis_type == "horizontal":
            Rf = np.broadcast_to(yf - c_f, X_grid.shape)
            Rg = np.broadcast_to(yg - c_f, X_grid.shape)
            ax3d.plot_surface(X_grid, c_f + Rf * np.cos(T_grid), Rf * np.sin(T_grid), color="#3b82f6", alpha=0.65)
            ax3d.plot_surface(X_grid, c_f + Rg * np.cos(T_grid), Rg * np.sin(T_grid), color="#f97316", alpha=0.55)
            ax3d.set_xlabel("x")
            ax3d.set_ylabel("y")
            ax3d.set_zlabel("z")
        else:
            R_grid = X_grid - c_f
            Zf = np.broadcast_to(yf, X_grid.shape)
            Zg = np.broadcast_to(yg, X_grid.shape)
            ax3d.plot_surface(c_f + R_grid * np.cos(T_grid), R_grid * np.sin(T_grid), Zf, color="#3b82f6", alpha=0.65)
            ax3d.plot_surface(c_f + R_grid * np.cos(T_grid), R_grid * np.sin(T_grid), Zg, color="#f97316", alpha=0.55)
            ax3d.set_xlabel("x")
            ax3d.set_ylabel("depth")
            ax3d.set_zlabel("y")
    ax3d.set_title(f"3D Solid (V ≈ {result.numeric_volume:.6f})")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
