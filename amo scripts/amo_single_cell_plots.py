#!/usr/bin/env python3
"""
05___overview_stats.py

Load the unified single-cell tracking file, compute informations and save distribution plots for:

- speed
- kalman_speed
- angular_velocity
- body_angular_velocity
- curvature
- straightness_10s
- cum_turning_10s
- length (converted to µm)
- width (converted to µm)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from pathlib import Path
from interface import *
from trajectories.magic_loading import *
from trajectories.trajectory_analysis import *
from pathlib import Path
import sys
from datetime import datetime
from amo_analyses import (
    add_final_motion_features,
)

# ==========================================================
# CONSTANTS
# ==========================================================


# Savitzky–Golay smoothing for x,y before computing speed & angular_velocity
USE_SAVGOL = True
SAVGOL_WINDOW_FRAMES = 5      # must be odd; ~0.25 s at 20 Hz
SAVGOL_POLYORDER = 2

# Optional: mask speed at very low values (affects speed column only)
LOW_SPEED_MASK = 2.0  # µm/s; set to None to disable

# Curvature computation: mask frames below this speed
CURVATURE_SPEED_THRESH = 10.0  # µm/s

# Sliding-window spatial features
STRAIGHTNESS_WINDOW_SEC = 10.0
CUM_TURNING_WINDOW_SEC = 10.0


# ==========================================================
# AUTO-LOGGING  
# ==========================================================

def auto_log(folder):
    script = Path(__file__).stem
    # Log goes into the same recording directory
    reports = Path(folder) / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    log_path = reports / f"{script}.txt"
    log = open(log_path, "w", encoding="utf-8")
    
    class Tee:
        write = lambda s, o: [f.write(o) or f.flush() for f in s.f]
        flush = lambda s: [f.flush() for f in s.f]
        def __init__(s, *f): s.f = f
    
    sys.stdout = sys.stderr = Tee(sys.stdout, log)
    print(f"{script} | {datetime.now().isoformat()}")




 
# ==========================================================
# Plotting
# ==========================================================


def plot_signal_timeseries_and_dist(
    df,
    col,
    fps,
    time_col="frame",
    time_unit="sec",
    output_dir=None,
    figsize_top=(10, 4),      # time series panel
    figsize_bottom=5,         # square panel side length in inches
    title=None,
    hist_bins=50,
    kde=True,
    color="#1f77b4",
    alpha=0.7,
    show_grid=True,
    ylim=None,
    xlim=None,
    save_dpi=150,
):
    """
    Plot a signal as:
      - Top: time series (signal vs time) in a rectangular panel.
      - Bottom: distribution (histogram + optional KDE) in a square panel.

    The bottom panel is explicitly square and spaced so it does not
    overlap the top panel's axes/labels.

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe.
    col : str
        Column name to plot.
    fps : float
        Frame rate.
    time_col : str
        Column to use for time axis ("frame" or "time_sec").
    time_unit : {"frame", "sec"}
        Whether to display x-axis in frames or seconds.
    output_dir : str or None
        Directory where the figure will be saved.
    figsize_top : tuple
        Figure size for the time series panel (width, height) in inches.
    figsize_bottom : float
        Side length of the square distribution panel in inches.
    title : str or None
        Plot title; if None, derived from col.
    hist_bins : int
        Number of histogram bins.
    kde : bool
        Whether to overlay a KDE on the histogram.
    color : str
        Main color for plots.
    alpha : float
        Transparency for histogram/KDE.
    show_grid : bool
        Whether to show grid on time series panel.
    ylim : tuple or None
        (ymin, ymax) for the time series y-axis.
    xlim : tuple or None
        (xmin, xmax) for the time axis (only affects top panel).
    save_dpi : int
        DPI for saving the figure.

    Returns
    -------
    fig, axes : matplotlib Figure and Axes array
    output_path : str or None
        Path where the figure was saved, or None if output_dir is None.
    """

    # Prepare data: drop NaNs in the signal column
    df_plot = df[df[col].notna()].copy()

    if len(df_plot) == 0:
        raise ValueError(f"No non-NaN data found for column: {col}")

    # Time vector
    if time_col == "frame":
        if time_unit == "sec":
            time = df_plot["frame"].to_numpy(dtype=float) / fps
            xlabel = "Time (s)"
        else:  # "frame"
            time = df_plot["frame"].to_numpy(dtype=float)
            xlabel = "Frame"
    else:
        time = df_plot[time_col].to_numpy(dtype=float)
        xlabel = "Time (s)" if time_unit == "sec" else "Frame"

    signal = df_plot[col].to_numpy(dtype=float)

    # Axis labels for y
    label_map = {
        "speed": "Speed (µm/s)",
        "kalman_speed": "Speed (µm/s)",
        "angular_velocity": "Angular velocity (deg/s)",
        "body_angular_velocity": "Angular velocity (deg/s)",
        "curvature": "Curvature (deg/µm)",
        "straightness_10s": "Straightness (D/L)",
        "cum_turning_10s": "Cumulative turning (deg)",
        "length_um": "Length (µm)",
        "width_um": "Width (µm)",
    }

    ylabel = label_map.get(col, col)

    if title is None:
        title = f"{col} over time"

    # ---- Combined figure ----

    # Extra gap between panels
    gap = 0.15  # fraction of figure height

    total_height = figsize_top[1] + figsize_bottom + gap
    fig = plt.figure(figsize=(figsize_top[0], total_height))

    # Top axes position: [left, bottom, width, height] in figure fraction
    top_left = 0.1
    top_width = 0.8

    top_bottom = 0.55 + gap
    top_height = 0.4

    ax_ts = fig.add_axes([top_left, top_bottom, top_width, top_height])

    ax_ts.plot(time, signal, color=color, linewidth=1.0)

    ax_ts.set_xlabel(xlabel)
    ax_ts.set_ylabel(ylabel)
    ax_ts.set_title(title)

    if show_grid:
        ax_ts.grid(True, linestyle="--", alpha=0.3)

    if ylim is not None:
        ax_ts.set_ylim(ylim)

    if xlim is not None:
        ax_ts.set_xlim(xlim)

    # Bottom (square) axes position
    # Make it square in figure coordinates by matching width and height
    bottom_left = 0.1
    bottom_width = 0.4   # square width in figure fraction
    bottom_height = bottom_width  # same → square

    bottom_bottom = 0.15

    ax_dist = fig.add_axes([bottom_left, bottom_bottom, bottom_width, bottom_height])

    # Histogram
    counts, bins, _ = ax_dist.hist(
        signal,
        bins=hist_bins,
        color=color,
        alpha=alpha,
        density=False,
        label="Histogram",
    )

    ax_dist.set_xlabel(ylabel)
    ax_dist.set_ylabel("Count")

    # KDE scaled to histogram counts
    if kde and len(signal) > 1:
        kde_func = gaussian_kde(signal)

        x_grid = np.linspace(
            signal.min(),
            signal.max(),
            200,
        )

        y_kde_density = kde_func(x_grid)

        bin_width = bins[1] - bins[0]
        N = len(signal)

        y_kde_scaled = y_kde_density * N * bin_width

        ax_dist.plot(
            x_grid,
            y_kde_scaled,
            color=color,
            linewidth=2.0,
            label="KDE",
        )

    ax_dist.legend(loc="upper right")

    # ------------------------------------------------------
    # Save figure
    # ------------------------------------------------------

    output_path = None

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

        safe_col = col.replace("/", "_").replace(" ", "_")
        output_path = os.path.join(
            output_dir,
            f"{safe_col}_timeseries.png",
        )

        fig.savefig(output_path, dpi=save_dpi, bbox_inches="tight")

    plt.close(fig)

    return fig, (ax_ts, ax_dist), output_path




# ==========================================================
# MAIN
# ==========================================================

def main():

    # ------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------
    filename = ask_open_tracking_file()
    FPS, PIXEL_SIZE_UM = guess_or_ask_fps_and_pixelsize(filename)
    folder = os.path.dirname(os.path.abspath(filename))
    auto_log(folder)

    # QC overview plots go into the same recording directory
    PLOT_DIR = os.path.abspath(f"{folder}/qc_overview")
    os.makedirs(PLOT_DIR, exist_ok=True)

    print("Loading tracking data")
    print(f"Input: {filename}")

    df = magic_load_trajectories(filename, link=False)

    # Convert pixels to um
    scale_lengths(df, PIXEL_SIZE_UM,FPS)

    df = filter_shape(df)

    # Ensure required body angle column exists
    if "angle" not in df.columns:
            raise RuntimeError(
                "Missing required column: 'angle' (body orientation from Norfair)"
            )
    
    print(
            f"Loaded rows: {len(df):,}"
        )

    # ------------------------------------------------------
    # 1. Compute Features
    # ------------------------------------------------------

    df = add_final_motion_features(
            df,
            fps=FPS,
            use_savgol=USE_SAVGOL,
            savgol_window_frames=SAVGOL_WINDOW_FRAMES,
            savgol_polyorder=SAVGOL_POLYORDER,
            low_speed_mask=LOW_SPEED_MASK,
            speed_col="speed",
            direction_raw_col="direction_angle_raw",
            kalman_col="kalman_speed",
            omega_col="angular_velocity",
            body_angle_raw_col="body_angle_raw",
            body_omega_col="body_angular_velocity",
            input_body_angle_col="angle",
            curvature_col="curvature",
            curvature_speed_thresh=CURVATURE_SPEED_THRESH,
            straightness_window_sec=STRAIGHTNESS_WINDOW_SEC,
            straightness_col_prefix="straightness",
            cum_turning_window_sec=CUM_TURNING_WINDOW_SEC,
            cum_turning_col_prefix="cum_turning",
    )

    # ------------------------------------------------------
    # 5. Ensure plots directory exists
    # ------------------------------------------------------

    os.makedirs(PLOT_DIR, exist_ok=True)

    print(f"\nPlots directory: {PLOT_DIR}")

    # ------------------------------------------------------
    # 6. Convert length and width from pixels to µm for plotting
    # ------------------------------------------------------

    df_plot = df.copy()

    df_plot["length_um"] = df_plot["length"] * PIXEL_SIZE_UM
    df_plot["width_um"] = df_plot["width"] * PIXEL_SIZE_UM

    # ------------------------------------------------------
    # 7. Define signals and colors
    # ------------------------------------------------------

    signals = [
        "speed",
        "kalman_speed",
        "angular_velocity",
        "body_angular_velocity",
        "curvature",
        "straightness_10s",
        "cum_turning_10s",
        "length_um",
        "width_um",
    ]

    signal_colors = {
        "speed": "#1f77b4",        # blue
        "kalman_speed": "#ff7f0e", # orange
        "angular_velocity": "#2ca02c",  # green
        "body_angular_velocity": "#17becf",  # cyan
        "curvature": "#9467bd",      # purple
        "straightness_10s": "#8c564b",# brown
        "cum_turning_10s": "#e377c2", # pink
        "length_um": "#d62728",    # red
        "width_um": "#1f77b4",     # blue (same as speed)
    }

    # ------------------------------------------------------
    # 8. Generate plots
    # ------------------------------------------------------

    print("\nGenerating plots")

    plot_paths = []

    for col in signals:

        color = signal_colors.get(col, "#1f77b4")
        fig, axes, output_path = plot_signal_timeseries_and_dist(
            df_plot,
            col,
            FPS,
            time_col="frame",
            time_unit="sec",
            output_dir=PLOT_DIR,
            color=color,
            hist_bins=50,
            kde=True,
            show_grid=True,
        )

        plot_paths.append(output_path)
        print(f"  {output_path}")

    print("\nDone")


if __name__ == "__main__":
    main()