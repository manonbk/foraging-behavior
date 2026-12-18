"""Shared helpers for the per-frame movement analysis."""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from interface import ask_open_tracking_file, guess_or_ask_fps_and_pixelsize

OUTPUT_DIRNAME = "movement_analysis"
BEHAVIOR_TABLE_NAME = "behavior_table.csv"

# scale -> column of the speed table
COL = {"log": "logv", "linear": "v"}


# ---------------------------------------------------
# SETUP (the block that used to be copy-pasted in every main)
# ------------------------------------------------------

@dataclass
class Setup:
    filename: str
    folder: str
    plot_dir: str
    fps: Optional[float] = None
    pixel_size_um: Optional[float] = None


def setup(need_scales=True):
    """Ask for the tracking file, create the output folder.

    need_scales=True also asks / guesses FPS and pixel size. Scripts that only read the
    behavior table can pass False and skip that dialog.
    """
    filename = ask_open_tracking_file()
    folder = os.path.dirname(os.path.abspath(filename))
    plot_dir = os.path.abspath(os.path.join(folder, OUTPUT_DIRNAME))
    os.makedirs(plot_dir, exist_ok=True)
    cfg = Setup(filename, folder, plot_dir)
    if need_scales:
        cfg.fps, cfg.pixel_size_um = guess_or_ask_fps_and_pixelsize(filename)
    return cfg


# ---------------------------------------------------
# BEHAVIOR TABLE (written by A01, read by A02-A06)
# ------------------------------------------------------

def col_of_scale(scale):
    if scale not in COL:
        raise ValueError("scale must be 'log' or 'linear'")
    return COL[scale]


def scale_of_col(col):
    return "log" if col == "logv" else "linear"


def prepare_table(tab):
    """Sort and validate the per-frame behavior table."""
    needed = {"seq_index", "id", "t", "v", "logv", "stop", "swim", "bout"}
    missing = needed - set(tab.columns)
    if missing:
        raise ValueError(f"missing columns in behavior table: {sorted(missing)}")
    tab = tab.sort_values(["seq_index", "t"]).reset_index(drop=True)
    tab["stop"] = tab["stop"].astype(bool)
    tab["swim"] = tab["swim"].astype(bool)
    return tab


def bin_duration(tab):
    """Duration of one observation (s) = median time step inside sequences."""
    return float(tab.groupby("seq_index")["t"].diff().median())


def lagged(tab, col, n):
    """Value of `col` n bins later in the same sequence (NaN when it would leave the sequence)."""
    return tab.groupby("seq_index")[col].shift(-n)


def load_behavior_table(plot_dir):
    """Read and prepare the table written by A01_swim_stop.py."""
    path = os.path.join(plot_dir, BEHAVIOR_TABLE_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run A01_swim_stop.py first.")
    return prepare_table(pd.read_csv(path))


def build_bouts(tab, dt):
    """Return one row per consecutive stop, swim, or unclassified run."""
    df = tab.copy()
    df["state"] = np.select(
        [df["stop"].astype(bool), df["swim"].astype(bool)],
        ["stop", "swim"],
        default="other",
    )
    bouts = (
        df.groupby(["seq_index", "bout"], sort=False)
        .agg(
            id=("id", "first"),
            state=("state", "first"),
            t_start=("t", "min"),
            n_frames=("t", "size"),
            v_mean=("v", "mean"),
        )
        .reset_index()
        .sort_values(["seq_index", "t_start"])
        .reset_index(drop=True)
    )
    bouts["dur"] = bouts["n_frames"] * dt
    bouts["censored"] = bouts["state"].eq("other")
    for _, rows in bouts.groupby("seq_index", sort=False):
        classified = rows.index[rows["state"].ne("other")]
        if len(classified):
            bouts.loc[classified[[0, -1]], "censored"] = True
    return bouts
