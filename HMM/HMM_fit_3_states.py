"""HMM à trois états pour la vitesse et l'alignement d'orientation."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.optimize import minimize
from scipy.special import ndtri

from .hmm_core import forward_loglik, transition_matrix, transition_powers, viterbi
from interface import ask_open_tracking_file, guess_or_ask_fps_and_pixelsize
from trajectories.magic_loading import magic_load_trajectories, magic_save_trajectories
from trajectories.trajectory_analysis import scale_lengths, segments_from_table

K = 3
STATE_NAMES = ['arret', 'nage_lente', 'nage_rapide']
EPS = 1e-10
COPULA_EPS = 1e-10


def calculate_orientation_alignment(df):
    """Calcule abs(cos(angle du corps - angle de trajectoire)), dans [0, 1]."""
    angles = df['angle'].to_numpy(dtype=float)
    vx = df['vx'].to_numpy(dtype=float)
    vy = df['vy'].to_numpy(dtype=float)
    speeds = np.hypot(vx, vy)
    valid = np.isfinite(angles) & np.isfinite(vx) & np.isfinite(vy) & (speeds > 0)

    alignment = np.full(len(df), np.nan)
    trajectory_angles = np.arctan2(vy[valid], vx[valid])
    alignment[valid] = np.abs(np.cos(angles[valid] - trajectory_angles))
    return alignment


def _unpack(theta):
    speed_increments = np.exp(theta[:K])
    speed_scales = np.cumsum(speed_increments)
    alignment_scales = np.exp(theta[K:2 * K])
    correlations = 0.995 * np.tanh(theta[2 * K:3 * K])

    start_logits = np.r_[theta[3 * K:3 * K + K - 1], 0.0]
    start_probabilities = np.exp(start_logits - start_logits.max())
    start_probabilities /= start_probabilities.sum()

    transition_logits = theta[3 * K + K - 1:]
    transmat = transition_matrix(transition_logits, K)
    return speed_scales, alignment_scales, correlations, start_probabilities, transmat


def _rayleigh_logpdf(values, scales):
    return np.log(values) - 2 * np.log(scales) - values**2 / (2 * scales**2)


def _truncated_rayleigh_logpdf(values, scales):
    log_normalizer = np.log(-np.expm1(-1 / (2 * scales**2)))
    return _rayleigh_logpdf(values, scales) - log_normalizer


def _truncated_rayleigh_cdf(values, scales):
    normalizer = -np.expm1(-1 / (2 * scales**2))
    return -np.expm1(-(values**2) / (2 * scales**2)) / normalizer


def emission_logprob(speeds, alignments, theta):
    """Log p(vitesse, alignement | état), avec copule gaussienne par état."""
    speed_scales, alignment_scales, correlations, _, _ = _unpack(theta)
    speed_valid = np.isfinite(speeds)
    alignment_valid = np.isfinite(alignments)
    safe_speeds = np.maximum(np.where(speed_valid, speeds, EPS), EPS)
    safe_alignments = np.clip(np.where(alignment_valid, alignments, EPS), EPS, 1)

    log_emissions = np.zeros((len(speeds), K))
    for state in range(K):
        if np.any(speed_valid):
            log_emissions[speed_valid, state] += _rayleigh_logpdf(
                safe_speeds[speed_valid], speed_scales[state]
            )
        if np.any(alignment_valid):
            log_emissions[alignment_valid, state] += _truncated_rayleigh_logpdf(
                safe_alignments[alignment_valid], alignment_scales[state]
            )

        both_valid = speed_valid & alignment_valid
        if np.any(both_valid):
            u = np.clip(
                _rayleigh_cdf(safe_speeds[both_valid], speed_scales[state]),
                COPULA_EPS,
                1 - COPULA_EPS,
            )
            v = np.clip(
                _truncated_rayleigh_cdf(
                    safe_alignments[both_valid], alignment_scales[state]
                ),
                COPULA_EPS,
                1 - COPULA_EPS,
            )
            z_speed = ndtri(u)
            z_alignment = ndtri(v)
            rho = correlations[state]
            denominator = 2 * (1 - rho**2)
            log_copula = (
                -0.5 * np.log1p(-rho**2)
                + (
                    2 * rho * z_speed * z_alignment
                    - rho**2 * (z_speed**2 + z_alignment**2)
                ) / denominator
            )
            log_emissions[both_valid, state] += log_copula
    return log_emissions


def _rayleigh_cdf(values, scales):
    return -np.expm1(-(values**2) / (2 * scales**2))


def _initial_parameters(speeds, alignments, paired_speeds, paired_alignments):
    order = np.argsort(speeds)
    speed_groups = np.array_split(order, K)
    speed_group_scales = np.array([
        np.sqrt(np.mean(np.maximum(speeds[group], EPS) ** 2) / 2)
        for group in speed_groups
    ])
    speed_group_scales = np.maximum.accumulate(speed_group_scales)
    increments = np.diff(np.r_[0.0, speed_group_scales])
    increments = np.maximum(increments, 1e-5)

    global_alignment_scale = np.sqrt(
        np.mean(np.maximum(alignments, EPS) ** 2) / 2
    ) if len(alignments) else 0.5
    alignment_scales = []
    paired_order = np.argsort(paired_speeds)
    paired_groups = np.array_split(paired_order, K)
    for group in paired_groups:
        group_alignments = paired_alignments[group]
        if len(group_alignments):
            scale = np.sqrt(np.mean(np.maximum(group_alignments, EPS) ** 2) / 2)
        else:
            scale = global_alignment_scale
        alignment_scales.append(np.clip(scale, 1e-3, 10))

    initial = np.r_[
        np.log(increments),
        np.log(alignment_scales),
        np.zeros(K),
        np.zeros(K - 1),
        np.full(K * (K - 1), -3.5),
    ]
    return initial


def _parameter_bounds():
    return (
        [(-12, 10)] * K
        + [(-7, 3)] * K
        + [(-3, 3)] * K
        + [(-8, 8)] * (K - 1)
        + [(-8, 8)] * (K * (K - 1))
    )


def plot_speed_vs_states(df, dt, names=None):
    names = names or STATE_NAMES
    colors = plt.get_cmap('tab10').colors
    fig, ax = plt.subplots(figsize=(15, 5))

    for segment in segments_from_table(df):
        segment = segment.dropna(subset=['speed', 'state'])
        if segment.empty:
            continue
        times = segment['frame'].to_numpy(dtype=float) * dt / 60
        states = segment['state'].to_numpy(dtype=int)
        ax.plot(times, segment['speed'], color='black', lw=0.4)

        starts = np.r_[0, np.flatnonzero(np.diff(states)) + 1]
        ends = np.r_[starts[1:], len(states)] - 1
        for start, end in zip(starts, ends):
            ax.axvspan(
                times[start],
                times[end] + dt / 60,
                color=colors[states[start] % len(colors)],
                alpha=0.2,
                linewidth=0,
            )

    ax.legend(handles=[
        Patch(facecolor=colors[state % len(colors)], alpha=0.3, label=names[state])
        for state in range(K)
    ])
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Speed (µm/s)')
    ax.set_title('HMM - 3 states')
    fig.tight_layout()
    return fig, ax


def fit_hmm_3_states(df, dt=1.0, save_dir=None, n_init=3, max_iter=500):
    """Ajuste un HMM à 3 états sur la vitesse et l'alignement d'orientation.

    Chaque observable suit une loi de Rayleigh par état. L'alignement est
    tronqué sur [0, 1], et une copule gaussienne modélise la dépendance entre
    les deux observables. Les états sont ordonnés par vitesse moyenne croissante.
    """
    required = {'id', 'frame', 'speed', 'angle', 'vx', 'vy'}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if n_init < 1:
        raise ValueError("n_init must be at least 1")

    data = df.copy()
    data['orientation_alignment'] = calculate_orientation_alignment(data)
    finite_speeds = data['speed'].to_numpy(dtype=float)
    finite_speeds = finite_speeds[np.isfinite(finite_speeds)]
    finite_alignments = data['orientation_alignment'].to_numpy(dtype=float)
    finite_alignments = finite_alignments[np.isfinite(finite_alignments)]
    if np.any(finite_speeds < 0):
        raise ValueError("Speed values must be non-negative")
    if np.any((finite_alignments < 0) | (finite_alignments > 1)):
        raise ValueError("Orientation alignment values must be between 0 and 1")
    if len(finite_speeds) < K or len(finite_alignments) == 0:
        raise ValueError("At least 3 speed values and one alignment value are required")

    segments = segments_from_table(data)
    sequences = []
    for segment in segments:
        speeds = segment['speed'].to_numpy(dtype=float)
        alignments = segment['orientation_alignment'].to_numpy(dtype=float)
        if np.any(np.isfinite(speeds) | np.isfinite(alignments)):
            sequences.append((speeds, alignments, segment.index))
    if not sequences:
        raise ValueError("No valid speed or orientation-alignment observations")

    observed_speed = np.concatenate([
        speeds[np.isfinite(speeds)]
        for speeds, _, _ in sequences
    ])
    observed_alignment = np.concatenate([
        alignments[np.isfinite(alignments)]
        for _, alignments, _ in sequences
    ])
    paired_speeds = np.concatenate([
        speeds[np.isfinite(speeds) & np.isfinite(alignments)]
        for speeds, alignments, _ in sequences
    ])
    paired_alignments = np.concatenate([
        alignments[np.isfinite(speeds) & np.isfinite(alignments)]
        for speeds, alignments, _ in sequences
    ])
    if len(observed_speed) < K or len(observed_alignment) == 0:
        raise ValueError(
            "The continuous segments must contain at least 3 speed values "
            "and one alignment value"
        )
    if len(paired_speeds) == 0:
        raise ValueError("At least one paired speed and alignment observation is required")
    n_observations = sum(
        np.count_nonzero(np.isfinite(speeds) | np.isfinite(alignments))
        for speeds, alignments, _ in sequences
    )
    initial = _initial_parameters(
        observed_speed,
        observed_alignment,
        paired_speeds,
        paired_alignments,
    )
    best_result = None
    best_score = -np.inf
    rng = np.random.default_rng(0)

    for init in range(n_init):
        theta0 = initial if init == 0 else initial + rng.normal(0, 0.2, len(initial))

        def negative_loglik(theta):
            _, _, _, start_probabilities, transition_matrix = _unpack(theta)
            log_start = np.log(start_probabilities)
            log_transition_powers = np.log(
                transition_powers(transition_matrix, start_probabilities, 1)
            )
            total = 0.0
            for speeds, alignments, _ in sequences:
                emissions = emission_logprob(speeds, alignments, theta)
                transition_indices = np.ones(len(speeds), dtype=np.int64)
                transition_indices[0] = 0
                total += forward_loglik(
                    emissions,
                    transition_indices,
                    log_transition_powers,
                    log_start,
                )
            return -total / n_observations

        result = minimize(
            negative_loglik,
            theta0,
            method='L-BFGS-B',
            bounds=_parameter_bounds(),
            options={'maxiter': max_iter},
        )
        score = -result.fun * n_observations
        if np.isfinite(score) and score > best_score:
            best_result = result
            best_score = score

    if best_result is None:
        raise RuntimeError("HMM optimization failed to find a finite likelihood")

    theta = best_result.x
    speed_scales, alignment_scales, correlations, start_probabilities, transition_matrix = (
        _unpack(theta)
    )
    log_start = np.log(start_probabilities)
    log_transition_powers = np.log(
        transition_powers(transition_matrix, start_probabilities, 1)
    )

    output = data.copy()
    output['state'] = np.nan
    for speeds, alignments, index in sequences:
        emissions = emission_logprob(speeds, alignments, theta)
        transition_indices = np.ones(len(speeds), dtype=np.int64)
        transition_indices[0] = 0
        states = viterbi(
            emissions,
            transition_indices,
            log_transition_powers,
            log_start,
        )
        output.loc[index, 'state'] = states
    output['state_name'] = output['state'].map(dict(enumerate(STATE_NAMES)))

    n_parameters = len(theta)
    params = {
        'K': K,
        'state_names': STATE_NAMES,
        'speed_rayleigh_scales_um_s': speed_scales.tolist(),
        'alignment_truncated_rayleigh_scales': alignment_scales.tolist(),
        'gaussian_copula_correlations': correlations.tolist(),
        'start_probabilities': start_probabilities.tolist(),
        'transition_matrix': transition_matrix.tolist(),
        'mean_durations_s': (dt / (1 - np.diag(transition_matrix))).tolist(),
        'log_likelihood': float(best_score),
        'BIC': float(n_parameters * np.log(n_observations) - 2 * best_score),
        'observations': int(n_observations),
        'converged': bool(best_result.success),
    }

    print(f"{n_observations} observations, {len(sequences)} continuous segments")
    print(json.dumps(params, indent=2))
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        parameter_path = os.path.join(save_dir, 'hmm_3_states_parameters.json')
        with open(parameter_path, 'w', encoding='utf-8') as file:
            json.dump(params, file, indent=2)
    return output, params


if __name__ == "__main__":
    filename = ask_open_tracking_file()
    fps, pixel_size_um = guess_or_ask_fps_and_pixelsize(filename)
    dt = 1 / fps
    filepath, extension = os.path.splitext(filename)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(filename)), "HMM")
    os.makedirs(out_dir, exist_ok=True)

    df = magic_load_trajectories(filename, link=False)
    scale_lengths(df, pixel_size_um, fps)
    df, params = fit_hmm_3_states(df, dt=dt, save_dir=out_dir)
    magic_save_trajectories(df, filepath + "_HMM_3_states", extension)

    fig, _ = plot_speed_vs_states(df, dt, names=STATE_NAMES)
    fig.savefig(os.path.join(out_dir, "speed_v_states_3_states.png"), dpi=150)
    plt.show()
