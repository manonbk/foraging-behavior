"""Label each tracking frame as a swim or stop from its previous-frame displacement."""

import os

from trajectories.magic_loading import magic_load_trajectories
from trajectories.trajectory_analysis import scale_lengths

from .common import BEHAVIOR_TABLE_NAME, setup
from .speed_core import add_behavior_columns


def main():
    cfg = setup()
    table = magic_load_trajectories(cfg.filename, link=False)
    scale_lengths(table, cfg.pixel_size_um, cfg.fps)
    table = add_behavior_columns(table, cfg.fps)

    path = os.path.join(cfg.plot_dir, BEHAVIOR_TABLE_NAME)
    table.to_csv(path, index=False)
    print(
        f"Saved {len(table):,} frame rows to {path}; "
        f"{int(table['stop'].sum()):,} stops and {int(table['swim'].sum()):,} swims "
        f"(stop: displacement < 20 µm/frame)."
    )


if __name__ == "__main__":
    main()
