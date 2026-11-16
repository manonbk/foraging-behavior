"""
All pipeline to preprocess data from single cell recording 
(P01 (ROI) then P02 (dust remove) then P03 (interpolate)) and then compute amo's data
"""

import P01_ROI
from interface import *
from trajectories.magic_loading import *
from trajectories.trajectory_analysis import *
import P02_clean_detection as clean
import os
from P03_interpolate import interpolate

""" CONSTANTS"""

MIN_DIAMETER = 100 #um
MASK_DIAMETER=200 #um
MAX_GAP_FRAMES = 10 #for interpolation
UNIT="um"



""" STEP 1 : GET DATA and scale lengths"""
filename = ask_open_tracking_file()
fps, pixel_size = guess_or_ask_fps_and_pixelsize(filename)
dt = 1/fps
filepath, ext = os.path.splitext(filename)
folder = os.path.dirname(os.path.abspath(filename))

print(f"Starting preprocessing {filename}")
print(f"fps : {fps}, pixel size : {pixel_size}")

data = magic_load_trajectories(filename, link=False)
expected_frames=data["frame"].max() - data["frame"].min() + 1
initial_frames = data["frame"].nunique()

# VERIFIER POUR LES UNITES PCQ JE CROIS QUE TOUT EST DEJA EN um
scale_lengths(data, pixel_size, fps)

data = filter_shape(data)
frames_filtered=data["frame"].nunique()
before=len(data)
print("Expected total frames : ", expected_frames)
print("Initial Frames : ", initial_frames)
print("Filtered data frames : ", frames_filtered)
print("Frames removed by scale_lengths: ", initial_frames-frames_filtered)


##helper function to print info
def count_cells_per_frame(data, expected_frames=expected_frames):
    n_detections = data.groupby("frame").size()
    n_detections= n_detections.value_counts()
    n_detections = pd.concat([n_detections, pd.Series({0: expected_frames - data["frame"].nunique()}, index=[0])])
    print(n_detections)

print("CELL COUNTS in intial table : ")
count_cells_per_frame(data)



""" STEP 2 : SELECT ROI """
roi=P01_ROI.select_circular_roi(data, unit=UNIT, max_frame=10000)

if roi is not None:
    cx, cy, r = roi
    print(f"ROI CIRCLE coordinates: xcenter : {cx} {UNIT}, yventer {cy} {UNIT}, radius {r} {UNIT}")
    print("REMOVING DETECTIONS OUTSIDE ROI")
    data = P01_ROI.filter_remove_outside_roi(
        data, cx, cy, r
    )
    print(f"Rows removed: {before - len(data):,}")
    print(f"Rows remaining: {len(data):,}")

print("Saving ROI filtered trajectories")
magic_save_trajectories(data,filepath+"_ROI_filtered",ext)


"""STEP 3 : VALIDATE MOVING SEGMENTS, FIND AND REMOVE DUSTS"""


#segment_data=clean.label_segments(data,SEGMENTS, MIN_DIAMETER)
data=clean.label_segments(data, MIN_DIAMETER)
data, masks=clean.remove_competing_segments(data)
print("CELL COUNTS in table after removing competing still segments: ")
count_cells_per_frame(data)

data=clean.remove_segments_in_mask(data, masks, mask_diameter=MASK_DIAMETER)
print("CELL COUNTS in table after removing segments in masks: ")
count_cells_per_frame(data)

data=clean.enforce_one_id_per_frame(data)

print("CELL COUNTS after enforcing 1 id per frame : ")
count_cells_per_frame(data)

magic_save_trajectories(data,filepath+"_cleaned",ext)

""" STEP 4 : interpolate missing frames"""
print("Interpolating Missing Frames...")
data=interpolate(data, MAX_GAP_FRAMES, 1/fps)
print(" FINAL CELL COUNTS after interpolating : ")
count_cells_per_frame(data)
output_file=f"{folder}/tracking_dust_removed_{fps}_fps_{pixel_size}_um"
magic_save_trajectories(data,output_file,ext)



