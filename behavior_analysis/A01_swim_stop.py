"""Link detections with Trackpy and classify long tracks as stops."""

import os

import pandas as pd

from trajectories import linking
from trajectories.magic_loading import magic_load_trajectories
from trajectories.trajectory_analysis import scale_lengths, trajectories_from_table

from .common import BEHAVIOR_TABLE_NAME, setup
from .speed_core import add_behavior_columns

MAX_LINK_DISTANCE_UM = 50.0
MAX_MISSING_IMAGES = 5


def main():
    cfg = setup()
    table = magic_load_trajectories(cfg.filename, link=False)
    scale_lengths(table, cfg.pixel_size_um, cfg.fps)

    attached_tracks = linking.trackpy_track(
        table,
        search_range=MAX_LINK_DISTANCE_UM,
        memory=MAX_MISSING_IMAGES,
    )
    trajectories = trajectories_from_table(attached_tracks)
    if not trajectories:
        raise ValueError("Trackpy did not return any trajectories.")

    labeled_tracks = []
    sequence_offset = 0
    for trajectory in trajectories:
        labeled = add_behavior_columns(trajectory, cfg.fps)
        labeled["seq_index"] += sequence_offset
        sequence_offset = int(labeled["seq_index"].max()) + 1
        labeled_tracks.append(labeled)
    table = pd.concat(labeled_tracks, ignore_index=True)

    path = os.path.join(cfg.plot_dir, BEHAVIOR_TABLE_NAME)
    table.to_csv(path, index=False)
    stop_tracks = table.loc[table["stop"], "id"].nunique()
    swim_tracks = table.loc[table["swim"], "id"].nunique()
    print(
        f"Saved {len(table):,} detections from {table['id'].nunique():,} Trackpy tracks to {path}; "
        f"{stop_tracks:,} stop tracks (at least 1 s) and {swim_tracks:,} swim tracks "
        f"(link range {MAX_LINK_DISTANCE_UM:g} µm, memory {MAX_MISSING_IMAGES} frames)."
    )


if __name__ == "__main__":
    main()
