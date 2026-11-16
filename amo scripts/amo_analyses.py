# analysis.py

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import savgol_filter

# ==========================================================
# INTERNAL: 2D constant-velocity Kalman filter
# ==========================================================

def _kalman_2d_cv(x, y, dt, Q_scale=1e-3, R_scale=1.0):
    """
    Run a 2D constant-velocity Kalman filter on position data.

    State: [x, y, vx, vy]
    Measurement: [x, y]

    Parameters
    ----------
    x : np.ndarray
        1D array of x positions (µm), length N.
    y : np.ndarray
        1D array of y positions (µm), length N.
    dt : float
        Time step (seconds).
    Q_scale : float
        Scaling factor for process noise covariance.
    R_scale : float
        Scaling factor for measurement noise covariance.

    Returns
    -------
    vx_filt : np.ndarray
        Filtered vx estimates, length N.
    vy_filt : np.ndarray
        Filtered vy estimates, length N.
    """

    N = len(x)

    # State: [x, y, vx, vy]
    # Initial state: use first position, zero velocity
    state = np.array([x[0], y[0], 0.0, 0.0], dtype=float)

    # State transition matrix for constant velocity
    F = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    # Process noise covariance (tunable via Q_scale)
    # Simple model: noise mainly on velocity components
    Q = (
        np.array(
            [
                [dt**4 / 4, 0, dt**3 / 2, 0],
                [0, dt**4 / 4, 0, dt**3 / 2],
                [dt**3 / 2, 0, dt**2, 0],
                [0, dt**3 / 2, 0, dt**2],
            ],
            dtype=float,
        )
        * Q_scale
    )

    # Measurement matrix: we observe x and y
    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    # Measurement noise covariance (tunable via R_scale)
    R = np.eye(2, dtype=float) * R_scale

    # Initial covariance: fairly uncertain
    P = np.eye(4, dtype=float) * 1e2

    vx_filt = np.zeros(N, dtype=float)
    vy_filt = np.zeros(N, dtype=float)

    for i in range(N):
        # --- Predict ---
        state = F @ state
        P = F @ P @ F.T + Q

        # --- Update ---
        z = np.array([x[i], y[i]], dtype=float)

        # Handle NaNs: if measurement is NaN, skip update
        if np.any(np.isnan(z)):
            # No measurement update; just store predicted velocities
            vx_filt[i] = state[2]
            vy_filt[i] = state[3]
            continue

        y_res = z - (H @ state)  # residual

        S = H @ P @ H.T + R  # residual covariance

        # Kalman gain
        K = P @ H.T @ np.linalg.inv(S)

        # Update state
        state = state + K @ y_res

        # Update covariance
        I4 = np.eye(4, dtype=float)
        P = (I4 - K @ H) @ P

        vx_filt[i] = state[2]
        vy_filt[i] = state[3]

    return vx_filt, vy_filt


# ==========================================================
# PUBLIC: add_kalman_speed
# ==========================================================

def add_kalman_speed(
    df,
    fps,
    col_name="kalman_speed",
    overwrite=False,
):
    """
    Add or update a Kalman-smoothed speed column (µm/s).

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: "frame", "x", "y", "id".
    fps : float
        Frame rate (frames per second).
    col_name : str
        Output column name for Kalman speed (default: "kalman_speed").
    overwrite : bool
        If True, recompute even if col_name exists.

    Returns
    -------
    df : pd.DataFrame
        Same dataframe with col_name added/updated.
    newly_computed : bool
        True if the column was (re)computed; False if reused.
    """

    if (col_name in df.columns) and (not overwrite):
        return df, False

    df = df.copy()

    # Ensure sorted by id, frame
    df = df.sort_values(["id", "frame"]).reset_index(drop=True)

    dt = 1.0 / fps

    kalman_speed = np.full(len(df), np.nan, dtype=float)

    for _, grp in df.groupby("id", sort=True):

        idx = grp.index.to_numpy()
        frames = grp["frame"].to_numpy(dtype=float)
        x = grp["x"].to_numpy(dtype=float)
        y = grp["y"].to_numpy(dtype=float)

        # Skip if less than 2 points
        if len(x) < 2:
            continue

        vx_filt, vy_filt = _kalman_2d_cv(x, y, dt)

        speed_filt = np.sqrt(vx_filt**2 + vy_filt**2)

        kalman_speed[idx] = speed_filt

    df[col_name] = kalman_speed

    return df, True




# ==========================================================
# INTERNAL: unwrap angles in degrees
# ==========================================================

def _angular_velocity_from_unwrapped_angle(
    df,
    fps,
    unwrapped_angle_col,
    out_col,
):
    """
    Compute angular velocity (deg/s) from an already-unwrapped angle column.

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: "frame", "id", unwrapped_angle_col.
    fps : float
        Frame rate.
    unwrapped_angle_col : str
        Column name with unwrapped angles in degrees.
    out_col : str
        Output column name for angular velocity (deg/s).

    Returns
    -------
    angular_vel : np.ndarray
        Array of angular velocity values (same length as df).
    """
    df = df.sort_values(["id", "frame"]).reset_index(drop=True)

    angular_vel = np.full(len(df), np.nan, dtype=float)

    for _, grp in df.groupby("id", sort=True):
        idx = grp.index.to_numpy()
        frames = grp["frame"].to_numpy(dtype=float)
        angles = grp[unwrapped_angle_col].to_numpy(dtype=float)

        if len(angles) < 2:
            angular_vel[idx] = np.nan
            continue

        dtheta = np.diff(angles)          # degrees
        dframe = np.diff(frames)          # frames
        dt = dframe / fps                 # seconds

        omega = np.full(len(angles), np.nan, dtype=float)

        valid = (
            (dframe == 1)
            & (~np.isnan(dtheta))
            & (~np.isnan(dt))
            & (dt != 0)
        )

        omega[:-1][valid] = dtheta[valid] / dt[valid]
        angular_vel[idx] = omega

    return angular_vel


def _unwrap_body_angle_pi_symmetric(angle_deg):
    """
    Unwrap a body/posture angle with front/back (π) symmetry.

    Implements:
        θ_unwrapped = 0.5 * unwrap(2 * θ)

    Parameters
    ----------
    angle_deg : np.ndarray
        1D array of angles in degrees. May contain NaNs.

    Returns
    -------
    unwrapped_deg : np.ndarray
        Unwrapped angles in degrees, same shape as input.
    """
    angle_deg = np.asarray(angle_deg, dtype=float)
    mask_nan = np.isnan(angle_deg)

    # Convert to radians, temporarily filling NaNs with 0
    angle_rad = np.deg2rad(angle_deg)
    angle_rad_filled = angle_rad.copy()
    if np.any(mask_nan):
        angle_rad_filled[mask_nan] = 0.0

    # Double, unwrap, halve
    doubled = 2.0 * angle_rad_filled
    unwrapped_doubled = np.unwrap(doubled)
    unwrapped_rad = 0.5 * unwrapped_doubled

    unwrapped_deg = np.rad2deg(unwrapped_rad)
    if np.any(mask_nan):
        unwrapped_deg[mask_nan] = np.nan

    return unwrapped_deg


def _unwrap_degrees(angles_deg):
    """
    Unwrap an array of angles given in degrees, avoiding ±180° jumps.

    Parameters
    ----------
    angles_deg : np.ndarray
        1D array of angles in degrees. May contain NaNs.

    Returns
    -------
    unwrapped : np.ndarray
        Unwrapped angles in degrees, same shape as input.
    """
    angles_deg = angles_deg.astype(float, copy=True)

    # Work in radians using numpy's unwrap, then convert back
    mask_nan = np.isnan(angles_deg)

    # Convert to radians, temporarily filling NaNs with 0
    angles_rad = np.deg2rad(angles_deg)
    angles_rad_filled = angles_rad.copy()
    if np.any(mask_nan):
        angles_rad_filled[mask_nan] = 0.0

    unwrapped_rad = np.unwrap(angles_rad_filled)

    # Restore NaNs
    unwrapped_deg = np.rad2deg(unwrapped_rad)
    if np.any(mask_nan):
        unwrapped_deg[mask_nan] = np.nan

    return unwrapped_deg


# ==========================================================
# PUBLIC: add_angular_velocity
# ==========================================================

def add_angular_velocity(
    df,
    fps,
    angle_col="direction_angle",
    out_col="angular_velocity",
    overwrite=False,
):
    """
    Add or update an angular velocity column (deg/s).

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: "frame", "id", angle_col.
    fps : float
        Frame rate.
    angle_col : str
        Column with heading angle in degrees.
    out_col : str
        Output column name (default: "angular_velocity").
    overwrite : bool
        If True, recompute even if out_col exists.

    Returns
    -------
    df : pd.DataFrame
        Same dataframe with out_col added/updated.
    newly_computed : bool
        True if computed; False if reused.
    """

    if (out_col in df.columns) and (not overwrite):
        return df, False

    df = df.copy()

    # Ensure sorted by id, frame
    df = df.sort_values(["id", "frame"]).reset_index(drop=True)

    angular_vel = np.full(len(df), np.nan, dtype=float)

    for _, grp in df.groupby("id", sort=True):

        idx = grp.index.to_numpy()
        frames = grp["frame"].to_numpy(dtype=float)
        angles = grp[angle_col].to_numpy(dtype=float)

        if len(angles) < 2:
            continue

        # Unwrap angles to avoid ±180° discontinuities
        angles_unwrapped = _unwrap_degrees(angles)

        # Differences
        dtheta = np.diff(angles_unwrapped)  # degrees
        dframe = np.diff(frames)            # frames

        # Only define angular velocity for consecutive frames
        dt = dframe / fps  # seconds

        omega = np.full(len(angles), np.nan, dtype=float)

        # Consecutive frames: dframe == 1 and valid angles
        valid = (dframe == 1) & (~np.isnan(dtheta)) & (~np.isnan(dt)) & (dt != 0)

        omega[:-1][valid] = dtheta[valid] / dt[valid]

        # Assign to output array at correct indices
        angular_vel[idx] = omega

    df[out_col] = angular_vel

    return df, True


# ==========================================================
# PUBLIC: add_trajectory_curvature
# ==========================================================

def add_trajectory_curvature(
    df,
    omega_col="angular_velocity",
    speed_col="kalman_speed",
    out_col="curvature",
    speed_thresh=10.0,  # µm/s, mask frames below this speed
):
    """
    Compute trajectory curvature κ(t) = ω_motion(t) / v(t).

    Curvature has units deg/µm (if ω is in deg/s and v in µm/s).
    Frames with speed below `speed_thresh` or NaN are set to NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: omega_col, speed_col.
    omega_col : str
        Column name for motion-based angular velocity (deg/s).
    speed_col : str
        Column name for speed (µm/s).
    out_col : str
        Output column name for curvature.
    speed_thresh : float
        Minimum speed to compute curvature; below this, κ is set to NaN.

    Returns
    -------
    df : pd.DataFrame
        Same dataframe with added column `out_col`.
    """

    df = df.copy()

    omega = df[omega_col].to_numpy(dtype=float)
    speed = df[speed_col].to_numpy(dtype=float)

    # Initialize curvature as NaN
    kappa = np.full_like(omega, np.nan, dtype=float)

    # Valid frames: both omega and speed finite, and speed >= thresh
    valid = (
        (~np.isnan(omega)) &
        (~np.isnan(speed)) &
        (speed >= speed_thresh) &
        (speed > 0.0)
    )

    # Compute curvature where valid
    kappa[valid] = omega[valid] / speed[valid]

    df[out_col] = kappa

    return df

# ==========================================================
# PUBLIC: add_sliding_window_straightness
# ==========================================================

def add_sliding_window_straightness(
    df,
    fps,
    window_sec=10.0,
    x_col="x",
    y_col="y",
    out_col_prefix="straightness",
    assign_to_center=True,
):
    """
    Compute straightness index S = net displacement / path length
    over sliding windows.

    For each window of length `window_sec`:
      - D = sqrt( (x_end - x_start)^2 + (y_end - y_start)^2 )
      - L = sum of step lengths within the window
      - S = D / L

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: frame, x_col, y_col.
    fps : float
        Frame rate.
    window_sec : float
        Window length in seconds.
    x_col : str
        Column name for x position.
    y_col : str
        Column name for y position.
    out_col_prefix : str
        Prefix for output column; final name will be
        f"{out_col_prefix}_{int(window_sec)}s".
    assign_to_center : bool
        If True, assign one S value per window to the center frame.
        If False, fill all frames in the window with the same S.

    Returns
    -------
    df : pd.DataFrame
        Same dataframe with added straightness column(s).
    """

    df = df.copy()

    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)

    N = len(df)
    W = int(round(window_sec * fps))  # window length in frames

    if W < 2:
        raise ValueError("window_sec * fps must be at least 2 frames")

    # Initialize straightness as NaN
    S = np.full(N, np.nan, dtype=float)

    # Pre-compute step lengths
    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)  # length N-1

    for start in range(0, N - W + 1):
        end = start + W - 1

        # Net displacement
        dx_net = x[end] - x[start]
        dy_net = y[end] - y[start]
        D = np.sqrt(dx_net**2 + dy_net**2)

        # Total path length over window: sum of ds from start to end-1
        L = np.sum(ds[start:end])

        if L > 0:
            s_val = D / L
        else:
            s_val = np.nan

        if assign_to_center:
            center = start + W // 2
            S[center] = s_val
        else:
            S[start:end+1] = s_val

    out_col = f"{out_col_prefix}_{int(window_sec)}s"
    df[out_col] = S

    return df

# ==========================================================
# PUBLIC: add_sliding_window_cum_turning
# ==========================================================

def add_sliding_window_cum_turning(
    df,
    fps,
    window_sec=10.0,
    omega_col="angular_velocity",
    out_col_prefix="cum_turning",
    assign_to_center=True,
):
    """
    Compute cumulative signed turning (net Δθ) over sliding windows
    by integrating angular velocity.

    For each window of length `window_sec`:
      - Δθ = sum(ω_motion * dt) over the window (in degrees).

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: omega_col.
    fps : float
        Frame rate.
    window_sec : float
        Window length in seconds.
    omega_col : str
        Column name for motion-based angular velocity (deg/s).
    out_col_prefix : str
        Prefix for output column; final name will be
        f"{out_col_prefix}_{int(window_sec)}s".
    assign_to_center : bool
        If True, assign one value per window to the center frame.
        If False, fill all frames in the window with the same value.

    Returns
    -------
    df : pd.DataFrame
        Same dataframe with added cumulative turning column(s).
    """

    df = df.copy()

    omega = df[omega_col].to_numpy(dtype=float)
    dt = 1.0 / fps

    N = len(df)
    W = int(round(window_sec * fps))  # window length in frames

    if W < 2:
        raise ValueError("window_sec * fps must be at least 2 frames")

    # Initialize cumulative turning as NaN
    Theta = np.full(N, np.nan, dtype=float)

    for start in range(0, N - W + 1):
        end = start + W - 1

        # Integrate omega over window: sum(omega * dt)
        w_seg = omega[start:end+1]
        valid = ~np.isnan(w_seg)

        if valid.sum() < 2:
            continue

        delta_theta = np.sum(w_seg[valid] * dt)

        if assign_to_center:
            center = start + W // 2
            Theta[center] = delta_theta
        else:
            Theta[start:end+1] = delta_theta

    out_col = f"{out_col_prefix}_{int(window_sec)}s"
    df[out_col] = Theta

    return df



def add_final_motion_features(
    df,
    fps,
    use_savgol=True,
    savgol_window_frames=5,
    savgol_polyorder=2,
    low_speed_mask=None,
    speed_col="speed",
    direction_raw_col="direction_angle_raw",
    kalman_col="kalman_speed",
    omega_col="angular_velocity",
    body_angle_raw_col="body_angle_raw",
    body_omega_col="body_angular_velocity",
    input_body_angle_col="angle",
    # New spatial features
    curvature_col="curvature",
    curvature_speed_thresh=10.0,  # µm/s
    straightness_window_sec=10.0,
    straightness_col_prefix="straightness",
    cum_turning_window_sec=10.0,
    cum_turning_col_prefix="cum_turning",
):
    """
    Compute final motion and body-orientation features for a single-cell
    trajectory (all IDs already resolved).

    Adds/overwrites the following columns:

    - speed                 : instantaneous speed (µm/s) from smoothed x,y.
    - direction_angle_raw   : raw motion heading (deg) from raw x,y, no unwrap.
    - angular_velocity      : motion-based turning rate (deg/s), from
                              smoothed+unwrapped motion angle.
    - kalman_speed          : Kalman-filtered speed (µm/s).
    - body_angle_raw        : copy of input body angle (deg), as-is.
    - body_angular_velocity : body-based turning rate (deg/s), from
                              body_angle_raw with π-symmetric unwrapping.
    - curvature             : trajectory curvature κ = ω_motion / v (deg/µm),
                              masked at low speed.
    - straightness_Ws       : straightness index (D/L) over sliding windows
                              of length `straightness_window_sec` seconds.
    - cum_turning_Ws        : cumulative signed turning (deg) over sliding
                              windows of length `cum_turning_window_sec` seconds.

    Parameters
    ----------
    df : pd.DataFrame
        Tracking dataframe with at least: "frame", "id", "x", "y", "angle".
    fps : float
        Frame rate.
    use_savgol : bool
        If True, smooth x and y with Savitzky–Golay before computing
        speed and motion angle for angular_velocity.
    savgol_window_frames : int
        Window length in frames for Savitzky–Golay (must be odd).
    savgol_polyorder : int
        Polynomial order for Savitzky–Golay.
    low_speed_mask : float or None
        If not None, set speed to NaN where speed < low_speed_mask.
    speed_col : str
        Output speed column name.
    direction_raw_col : str
        Output direction_angle_raw column name.
    kalman_col : str
        Output kalman_speed column name.
    omega_col : str
        Output angular_velocity (motion-based) column name.
    body_angle_raw_col : str
        Output body_angle_raw column name.
    body_omega_col : str
        Output body_angular_velocity column name.
    input_body_angle_col : str
        Input column name for body angle (default: "angle").
    curvature_col : str
        Output column name for trajectory curvature.
    curvature_speed_thresh : float
        Minimum speed (µm/s) to compute curvature; below this, κ is NaN.
    straightness_window_sec : float
        Window length (seconds) for straightness index.
    straightness_col_prefix : str
        Prefix for straightness output column.
    cum_turning_window_sec : float
        Window length (seconds) for cumulative turning.
    cum_turning_col_prefix : str
        Prefix for cumulative turning output column.

    Returns
    -------
    df : pd.DataFrame
        Same dataframe with the above columns added/overwritten.
    """

    df = (
        df.sort_values(["id", "frame"])
        .reset_index(drop=True)
        .copy()
    )

    # ------------------------------------------------------
    # 1. Body angle raw (just copy existing angle)
    # ------------------------------------------------------

    if input_body_angle_col not in df.columns:
        raise RuntimeError(
            f"Missing required body angle column: {input_body_angle_col}"
        )

    df[body_angle_raw_col] = df[input_body_angle_col].astype(float).copy()

    # ------------------------------------------------------
    # 2. Smooth x, y if requested (for speed & angular_velocity)
    # ------------------------------------------------------

    if use_savgol:
        if savgol_window_frames % 2 == 0:
            savgol_window_frames += 1

        x_smooth = np.full(len(df), np.nan, dtype=float)
        y_smooth = np.full(len(df), np.nan, dtype=float)

        for _, grp in df.groupby("id", sort=True):
            idx = grp.index.to_numpy()
            x_raw = grp["x"].to_numpy(dtype=float)
            y_raw = grp["y"].to_numpy(dtype=float)

            if len(x_raw) < savgol_window_frames:
                x_smooth[idx] = x_raw
                y_smooth[idx] = y_raw
                continue

            x_smooth[idx] = savgol_filter(
                x_raw, savgol_window_frames, savgol_polyorder
            )
            y_smooth[idx] = savgol_filter(
                y_raw, savgol_window_frames, savgol_polyorder
            )

        x_use = x_smooth
        y_use = y_smooth
    else:
        x_use = df["x"].to_numpy(dtype=float)
        y_use = df["y"].to_numpy(dtype=float)

    # ------------------------------------------------------
    # 3. Compute speed and direction_angle_raw
    # ------------------------------------------------------

    dx = np.full(len(df), np.nan, dtype=float)
    dy = np.full(len(df), np.nan, dtype=float)
    dframe = np.full(len(df), np.nan, dtype=float)

    for _, grp in df.groupby("id", sort=True):
        idx = grp.index.to_numpy()
        x_grp = x_use[idx]
        y_grp = y_use[idx]
        f_grp = grp["frame"].to_numpy(dtype=float)

        dx[idx[:-1]] = np.diff(x_grp)
        dy[idx[:-1]] = np.diff(y_grp)
        dframe[idx[:-1]] = np.diff(f_grp)

    distance = np.sqrt(dx**2 + dy**2)

    speed = distance * fps / dframe
    speed[dframe != 1] = np.nan

    # Raw motion heading (no unwrapping)
    direction_angle_raw = np.degrees(np.arctan2(dy, dx))
    direction_angle_raw[dframe != 1] = np.nan

    # Optional low-speed mask for speed
    if low_speed_mask is not None:
        speed[speed < low_speed_mask] = np.nan

    df[speed_col] = speed
    df[direction_raw_col] = direction_angle_raw

    # ------------------------------------------------------
    # 4. Angular velocity (motion-based, smoothed + unwrapped)
    # ------------------------------------------------------

    # Smoothed motion angle (wrapped) from x_use, y_use
    theta_smooth = np.degrees(np.arctan2(dy, dx))
    theta_smooth[dframe != 1] = np.nan

    angular_vel = np.full(len(df), np.nan, dtype=float)

    for _, grp in df.groupby("id", sort=True):
        idx = grp.index.to_numpy()
        frames = grp["frame"].to_numpy(dtype=float)
        angles = theta_smooth[idx]

        if len(angles) < 2:
            continue

        # Unwrap with standard 2π symmetry
        angles_unwrapped = _unwrap_degrees(angles)

        dtheta = np.diff(angles_unwrapped)  # degrees
        dframe_grp = np.diff(frames)      # frames
        dt = dframe_grp / fps             # seconds

        omega = np.full(len(angles), np.nan, dtype=float)

        valid = (
            (dframe_grp == 1)
            & (~np.isnan(dtheta))
            & (~np.isnan(dt))
            & (dt != 0)
        )

        omega[:-1][valid] = dtheta[valid] / dt[valid]
        angular_vel[idx] = omega

    df[omega_col] = angular_vel

    # ------------------------------------------------------
    # 5. Kalman speed
    # ------------------------------------------------------

    df, _ = add_kalman_speed(
        df,
        fps,
        col_name=kalman_col,
        overwrite=True,
    )

    # ------------------------------------------------------
    # 6. Body angular velocity (from body_angle_raw, π-unwrapped)
    # ------------------------------------------------------

    # Unwrap body angle with π symmetry
    body_angle_unwrapped = _unwrap_body_angle_pi_symmetric(
        df[body_angle_raw_col].to_numpy(dtype=float)
    )

    # Temporarily store as a column to reuse helper
    tmp_unwrapped_col = "_body_angle_unwrapped_tmp"
    df[tmp_unwrapped_col] = body_angle_unwrapped

    body_omega = _angular_velocity_from_unwrapped_angle(
        df,
        fps,
        unwrapped_angle_col=tmp_unwrapped_col,
        out_col=body_omega_col,
    )

    df[body_omega_col] = body_omega
    df = df.drop(columns=[tmp_unwrapped_col])

    # ------------------------------------------------------
    # 7. Trajectory curvature κ = ω_motion / v
    # ------------------------------------------------------

    df = add_trajectory_curvature(
        df,
        omega_col=omega_col,
        speed_col=kalman_col,
        out_col=curvature_col,
        speed_thresh=curvature_speed_thresh,
    )

    # ------------------------------------------------------
    # 8. Sliding-window straightness
    # ------------------------------------------------------

    df = add_sliding_window_straightness(
        df,
        fps=fps,
        window_sec=straightness_window_sec,
        x_col="x",
        y_col="y",
        out_col_prefix=straightness_col_prefix,
        assign_to_center=True,
    )

    # ------------------------------------------------------
    # 9. Sliding-window cumulative turning
    # ------------------------------------------------------

    df = add_sliding_window_cum_turning(
        df,
        fps=fps,
        window_sec=cum_turning_window_sec,
        omega_col=omega_col,
        out_col_prefix=cum_turning_col_prefix,
        assign_to_center=True,
    )

    return df