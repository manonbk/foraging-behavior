"""
P02_clean_detections.py

Cleaning up false detections (stationary dust particles) in a single-cell
tracking table, based on validated "moving" segments/trajectories.

Pipeline:
1. label_segments            : adds segment_id + moving_segment
2. remove_competing_segments : in frames where a moving segment exists, removes
other detections AND their entire segment; 
stores the position of these segments (= dust)
3. remove_segments_in_mask   : removes unvalidated segments located entirely within
a mask (disk) centered on each known dust particle
4. enforce_one_id_per_frame  : verifies/enforces 1 detection per frame

Assumptions: columns "frame", "x", "y", "id"; x and y in the same unit as
MIN_DIAMETER / MASK_DIAMETER; `data` index is unique. The "conf" column is
optional.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from trajectories.trajectory_analysis import (
    segments_from_table,
    trajectories_from_table,
    diameter,
)

""" CONSTANTES  """
MIN_DIAMETER = 100    # um : un segment plus "étendu" que ça est considéré mobile
MASK_DIAMETER = 200   # um : diamètre du masque posé sur chaque poussière


# ----------------------------------------------------------------------------
# 1. Labelling des segments
# ----------------------------------------------------------------------------
def label_segments(data, min_diameter=MIN_DIAMETER):
    """Add 'segment_id' (int) et 'moving_segment' (bool) to data.
    si use_segments alors segments else trajectories"""
    pieces = segments_from_table(data)

    seg_ids = np.full(len(data), -1, dtype=np.int64)
    moving = np.zeros(len(data), dtype=bool)

    for i, seg in enumerate(pieces):
        pos = data.index.get_indexer(seg.index)   # positions (rapide), pas de .loc en boucle
        seg_ids[pos] = i
        moving[pos] = diameter(seg) > min_diameter

    orphans = seg_ids == -1
    if orphans.any():
        print(f"[labels] {orphans.sum()} lines with no segments -> segments singletons")
        seg_ids[orphans] = np.arange(len(pieces), len(pieces) + orphans.sum())

    #out = data.copy()
    data["segment_id"] = seg_ids
    data["moving_segment"] = moving

    n_moving = len({s for s, m in zip(seg_ids, moving) if m})
    print(f"[labels] {len(pieces)} segments, {n_moving} moving, {len(pieces) - n_moving} still")
    return data


# ----------------------------------------------------------------------------
# 2. Suppression des détections concurrentes d'un segment mobile
# ----------------------------------------------------------------------------
def remove_competing_segments(data):
    """
    For frames containing a validated moving segment, any unvalidated detection
    is discarded, along with the ENTIRE segment to which it belongs (even in
    frames without a moving segment). 

    Returns dust positions [N,2].
    """
    moving_frames = data.loc[data["moving_segment"], "frame"].unique()
    competing = (~data["moving_segment"]) & data["frame"].isin(moving_frames)

    kill_ids = data.loc[competing, "segment_id"].unique()
    kill = data["segment_id"].isin(kill_ids)

    # 1 mask position per segment (median : robuste au jitter du détecteur)
    dust = data.loc[kill].groupby("segment_id")[["x", "y"]].median().to_numpy()

    print(f"[compete] {len(kill_ids)} segments deleted ,({kill.sum()} lines), "
          f"{len(dust)} mask positions")
    data=data.loc[~kill]
    return data, dust


# ----------------------------------------------------------------------------
# 3. Masque sur les poussières
# ----------------------------------------------------------------------------
def remove_segments_in_mask(data, dust, mask_diameter=MASK_DIAMETER):
    """
   Removes unvalidated segments for which ALL detections lie within a
    disk (of diameter mask_diameter) centered on a known dust particle. 
    Moving segments are never affected.
    """
    if len(dust) == 0:
        return data

    radius = mask_diameter / 2
    tree = cKDTree(dust)

    cand = ~data["moving_segment"].to_numpy()
    if not cand.any():
        return data

    xy = data.loc[cand, ["x", "y"]].to_numpy()
    dist, _ = tree.query(xy, distance_upper_bound=radius)   # inf si hors rayon
    inside = np.isfinite(dist)

    seg_inside = pd.Series(inside).groupby(data.loc[cand, "segment_id"].to_numpy()).all()
    kill_ids = seg_inside.index[seg_inside.to_numpy()]
    kill = data["segment_id"].isin(kill_ids) & ~data["moving_segment"]

    print(f"[mask] {len(kill_ids)} segments entièrement dans le masque supprimés ({kill.sum()} lignes)")
    return data.loc[~kill]


# ----------------------------------------------------------------------------
# 4. Vérification : une seule détection par frame
# ----------------------------------------------------------------------------
def choose_closest_detection(detections, previous_position):
    """Return the candidate nearest to the previous (x, y) position."""
    print("[one_id] chosing closest id...")
    positions = detections[["x", "y"]].to_numpy(dtype=float)
    previous_position = np.asarray(previous_position, dtype=float)
    valid = np.isfinite(positions).all(axis=1)

    if not np.isfinite(previous_position).all():
        raise ValueError("The previous detection must have finite x and y.")
    if not valid.any():
        raise ValueError("No candidate detection has finite x and y.")

    distances = np.full(len(detections), np.inf)
    distances[valid] = np.hypot(
        positions[valid, 0] - previous_position[0],
        positions[valid, 1] - previous_position[1],
    )
    return detections.iloc[np.argmin(distances)]


def choose_highest_confidence_detection(detections):
    """Return the candidate with the highest finite confidence, if available."""
    print("[one_id] chosing highest confidence id...")
    confidence = pd.to_numeric(detections["conf"], errors="coerce").to_numpy(
        dtype=float
    )
    valid = np.isfinite(confidence)
    if not valid.any():
        return None

    confidence_scores = np.where(valid, confidence, -np.inf)
    return detections.iloc[np.argmax(confidence_scores)]


def enforce_one_id_per_frame(data, resolve=True):
    """
    Keep one detection per frame, preferring confidence over proximity.

    If resolve=True, choose the highest finite "conf" when available;
    otherwise choose the detection nearest to the one retained from the
    preceding observed frame. If neither choice is possible, raise ValueError.
    If resolve=False, duplicate detections are kept. All rows receive id=1.
    """
    counts = data.groupby("frame").size()
    multi = counts[counts > 1]
    print(f"[check] frames avec >1 détection : {len(multi)} / {len(counts)}")

    if len(multi) and resolve:
        selected_indices = []
        previous_detection = None

        for frame, detections in data.sort_values(
            "frame", kind="stable"
        ).groupby("frame", sort=True):
            if len(detections) == 1:
                chosen = detections.iloc[0]
            else:
                chosen = None
                if "conf" in detections.columns:
                    chosen = choose_highest_confidence_detection(detections)

                if chosen is None:
                    if previous_detection is None:
                        raise ValueError(
                            f"Frame {frame} has multiple detections, no usable "
                            "'conf' values, and no previous detection to use "
                            "as a reference."
                        )
                    chosen = choose_closest_detection(
                        detections, previous_detection[["x", "y"]].to_numpy()
                    )

            selected_indices.append(chosen.name)
            previous_detection = chosen

        data = data.loc[selected_indices].sort_values("frame", kind="stable")
        print(f"[check] résolu : {len(data)} lignes restantes")
    data["id"]=1
    return data


#
# If not yolo, we cant use enforce one id per frame. But we can remove segents with width and length outside of a cerain range
#

def filter_width_length(table, width_window, length_window):
    """Remove continuous segments entirely outside both size windows.

    A segment is kept if at least one of its detections falls within the
    width window, or at least one falls within the length window.
    Pass None for either window to derive it from that column's median.
    """
    if length_window is None:
        median_length = table["length"].median()
        length_window = (median_length * 0.5, median_length * 1.5)
        print("Median length:", median_length)

    if width_window is None:
        median_width = table["width"].median()
        width_window = (median_width * 0.5, median_width * 2)
        print("Median width:", median_width)

    for name, window in (
        ("width_window", width_window),
        ("length_window", length_window),
    ):
        if len(window) != 2 or window[0] > window[1]:
            raise ValueError(f"{name} must be a (minimum, maximum) pair.")

    remove = pd.Series(False, index=table.index)
    removed_segments = 0

    for _, trajectory in table.groupby("id", sort=True, dropna=False):
        trajectory = trajectory.sort_values("frame")
        segment_numbers = trajectory["frame"].diff().gt(1).cumsum()

        for _, segment in trajectory.groupby(segment_numbers, sort=False):
            has_valid_width = segment["width"].between(*width_window).any()
            has_valid_length = segment["length"].between(*length_window).any()
            if not has_valid_width and not has_valid_length:
                remove.loc[segment.index] = True
                removed_segments += 1

    print(
        f"[width/length] {removed_segments} segments removed "
        f"({int(remove.sum())} detections)"
    )
    return table.loc[~remove]


# ----------------------------------------------------------------------------
# Pipeline complet
# ----------------------------------------------------------------------------
def clean_detections(data,
                     min_diameter=MIN_DIAMETER, mask_diameter=MASK_DIAMETER,
                     resolve_duplicates=True):
    n0 = len(data)
    data = label_segments(data, min_diameter)
    data, dust = remove_competing_segments(data)
    data = remove_segments_in_mask(data, dust, mask_diameter)
    data=filter_width_length(data, None, None)
    data = enforce_one_id_per_frame(data, resolve=resolve_duplicates)
    print(f"[done] {n0} -> {len(data)} lignes ({n0 - len(data)} supprimées)")
    return data, dust