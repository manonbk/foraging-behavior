*Study or paramecium foraging behavior*

This repository help analysing data from paramecium recordings in Romain BRETTE's lab, ISIR

It is organized as follows

- folder preprocess helps to clean the raw detection and tracking data (the yolo output)
- folders interface (for interface tools) and trajectories (for trajectory analysis tools) are from romain_brett/Paramecium_behavior
- folder behavior_analysis contains some spatial and temporal empirical analysis of swim/stop behaviors
- folder HMM helps build a hidden markov model of the swim/stop behavior

## Installation

From the repository root, create an environment and install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The upstream `movie` module is not included in this repository. Add that module to
your Python environment separately to use movie-opening and video-annotation
features. Tracking-file selection and preprocessing do not import it unless a
movie is opened.

The `HMM_fit` script additionally requires `hmmlearn`. Install it with
`python -m pip install -r requirements-hmm.txt`. On Windows, `hmmlearn` builds a
native extension, so Microsoft C++ Build Tools may be needed.

The custom HMM scripts (`HMM_fit_homemade` and `HMM_fit_3_states`) use the
dependencies in `requirements.txt`.

Trackpy is installed with the main requirements and is used by
`A01_swim_stop` to link detections. Norfair remains an optional integration;
install it separately with `python -m pip install norfair` if needed.

## Running

Run package scripts from the repository root with `python -m`, for example:

```powershell
python -m preprocess.preprocess_single_cell
python -m behavior_analysis.A01_swim_stop
python -m behavior_analysis.A02_durations
python -m behavior_analysis.A04_spatial_occupancy
python -m HMM.HMM_fit
python -m HMM.HMM_fit_3_states
```

`A01_swim_stop` scales coordinates to µm, then uses Trackpy to link detections
within 50 µm, allowing up to 5 missing frames. It writes one row per detection
to `behavior_table.csv` in the selected recording's `movement_analysis`
directory. A Trackpy trajectory spanning at least 1 second (at least `fps`
frames, including missing frames within the track) is labelled `stop`; shorter
trajectories are labelled `swim`. The table also includes displacement and
per-second speed columns. Separate `stops.csv` and `swims.csv` files are not
produced.

Because this classifier assigns one state to each complete Trackpy trajectory,
analyses that require stop/swim transitions within a trajectory (including A05
and A06) do not apply to this table.