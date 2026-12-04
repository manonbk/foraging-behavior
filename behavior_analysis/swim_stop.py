import sys
from pathlib import Path
# Add repository root to Python path
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from trajectories import linking
from trajectories.magic_loading import magic_load_trajectories
#from trajectories.trajectory_analysis import scale_lengths
from interface import *

MAX_SPEED = 170 #um/s
MAX_MISSING_IMAGES = 10


def main():

    # -------------------------
    # OPEN DATA
    # --------------------

    filename = ask_open_tracking_file()
    fps, pixel_size = guess_or_ask_fps_and_pixelsize(filename)

    table = magic_load_trajectories(filename, link=False)
    #scale_lengths(table, fps, pixel_size)


    # FIND IMMOBILE CELLS
    attached_tracks = linking.trackpy_track(table, search_range=MAX_SPEED/fps, memory=MAX_MISSING_IMAGES)
    attached_tracks['stop'] = attached_tracks.groupby('particle')['particle'].transform('size') >= fps

    attached_tracks.to_csv(filename, sep="\t", index=False)
    print(
        f"Saved {len(table):,} frame rows to {filename}; "
        f"{int(table['stop'].sum()):,} stop rows and "
        f"{int(table['swim'].sum()):,} swim rows "
        f"(minimum stop duration: 1 second at {fps:g} fps)."
    )


if __name__ == "__main__":
    main()