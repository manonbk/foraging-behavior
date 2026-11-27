"""Frame-by-frame swim / stop classification."""

import numpy as np
import pandas as pd


STOP_DISTANCE_UM = 15.0


def add_behavior_columns(table, fps, stop_distance_um=STOP_DISTANCE_UM):
    """Add frame displacement, speed, and behavior labels to a tracking table.

    A row is labelled using the displacement from the previous consecutive frame
    of the same id. Segment starts and rows after frame gaps have no measured
    displacement and are labelled neither swim nor stop.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number")
    if not np.isfinite(stop_distance_um) or stop_distance_um <= 0:
        raise ValueError("stop_distance_um must be a positive finite number")

    required = {"id", "frame", "x", "y"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"tracking table is missing columns: {sorted(missing)}")
    if table[list(required)].isna().any().any():
        raise ValueError("tracking table contains missing id, frame, x, or y values")

    out = table.sort_values(["id", "frame"]).reset_index(drop=True).copy()
    if out.duplicated(["id", "frame"]).any():
        raise ValueError("tracking table contains duplicate id/frame rows")
    out["t"] = out["frame"] / fps

    grouped = out.groupby("id", sort=False)
    dx = grouped["x"].diff()
    dy = grouped["y"].diff()
    frame_delta = grouped["frame"].diff()
    consecutive = frame_delta.eq(1)

    out["distance"] = np.hypot(dx, dy).where(consecutive)
    out["v"] = out["distance"] * fps
    out["logv"] = np.log10(out["v"].where(out["v"] > 0))

    measured = out["distance"].notna()
    out["stop"] = measured & out["distance"].lt(stop_distance_um)
    out["swim"] = measured & out["distance"].ge(stop_distance_um)

    segment_start = ~consecutive
    out["seq_index"] = segment_start.cumsum().astype(int) - 1
    state = np.select(
        [out["stop"], out["swim"]],
        ["stop", "swim"],
        default="other",
    )
    out["bout"] = (
        pd.Series(state, index=out.index)
        .groupby(out["seq_index"], sort=False)
        .transform(lambda values: values.ne(values.shift()).cumsum() - 1)
        .astype(int)
    )
    return out
