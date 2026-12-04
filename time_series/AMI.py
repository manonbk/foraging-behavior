
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from interface import ask_open_tracking_file, guess_or_ask_fps_and_pixelsize
from trajectories.magic_loading import magic_load_trajectories
from trajectories.trajectory_analysis import scale_lengths


def delay(array, tau):
    """
    Return the time-delayed array, aligned with array[tau:].

    Example:
    array = [0, 1, 2, 3, 4]
    delay(array, 2) -> [0, 1, 2]
    """
    if tau == 0:
        return array.copy()

    return array[:-tau]


def AMI(x, y, bins=30):
    """
    Estimate the mutual information between two variables
    using a 2D histogram.

    Returns the mutual information in nats.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Remove invalid values
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 10:
        return np.nan

    # Use common bin edges for both variables
    edges = np.histogram_bin_edges(
        np.concatenate([x, y]),
        bins=bins
    )

    # Joint probability distribution
    hist, _, _ = np.histogram2d(
        x, y,
        bins=(edges, edges)
    )

    pxy = hist / hist.sum()

    # Marginal distributions
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)

    # Expected joint distribution if x and y were independent
    px_py = np.outer(px, py)

    # Mutual information
    mask = pxy > 0

    mi = np.sum(
        pxy[mask] *
        np.log(pxy[mask] / px_py[mask])
    )

    return mi


def plot_AMI(data, fps, max_tau=100, bins=30):
    """
    Plot average mutual information between speed(t)
    and speed(t-tau).

    tau is expressed in frames.
    """

    speed = np.asarray(data["speed"], dtype=float)

    # Remove invalid values
    speed = speed[np.isfinite(speed)]

    ami = []
    taus = []

    for tau in range(1, min(max_tau, len(speed) - 1) + 1):

        current = speed[tau:]
        past = delay(speed, tau)

        mi = AMI(current, past, bins=bins)

        ami.append(mi)
        taus.append(tau)

    ami = np.asarray(ami)
    taus = np.asarray(taus)

    # Convert time delays from frames to seconds
    tau_seconds = taus / fps

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(tau_seconds, ami, marker="o", markersize=3)

    ax.set_xlabel("Time delay (s)")
    ax.set_ylabel("Mutual information (nats)")
    ax.set_title("Average Mutual Information")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig, ax


def main():

    filename = ask_open_tracking_file()

    folder = os.path.dirname(os.path.abspath(filename))

    plot_dir = os.path.abspath(
        os.path.join(folder, "time_series")
    )

    os.makedirs(plot_dir, exist_ok=True)

    fps, pixel_size_um = guess_or_ask_fps_and_pixelsize(filename)

    table = magic_load_trajectories(filename, link=False)

    scale_lengths(table, pixel_size_um, fps)

    fig, ax = plot_AMI(
        table,
        fps=fps,
        max_tau=100,
        bins=30
    )

    save_path = os.path.join(
        plot_dir,
        "average_mutual_information.png"
    )

    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    print(f"AMI plot saved to: {save_path}")


if __name__ == "__main__":
    main()
