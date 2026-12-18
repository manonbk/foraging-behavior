"""Reusable transition and inference routines for the HMM models."""
import numpy as np
from numba import njit


def transition_matrix(logits, K):
    log_matrix = np.zeros((K, K))
    log_matrix[~np.eye(K, dtype=bool)] = logits
    log_matrix -= log_matrix.max(axis=1, keepdims=True)
    matrix = np.exp(log_matrix)
    return matrix / matrix.sum(axis=1, keepdims=True)


def stationary(matrix):
    """Return the stationary distribution of a transition matrix."""
    K = len(matrix)
    system = matrix.T - np.eye(K)
    system[-1] = 1.0
    target = np.zeros(K)
    target[-1] = 1.0
    distribution = np.clip(np.linalg.solve(system, target), 1e-300, None)
    return distribution / distribution.sum()


def transition_powers(matrix, initial_distribution, max_gap):
    """Build A^g tables, with index 0 resetting rows to the initial distribution."""
    K = len(initial_distribution)
    powers = np.empty((max_gap + 1, K, K))
    powers[0] = np.tile(initial_distribution, (K, 1))
    powers[1] = matrix
    for gap in range(2, max_gap + 1):
        powers[gap] = powers[gap - 1] @ matrix
    return powers


@njit(cache=True)
def _logsumexp(values):
    maximum = np.max(values)
    if maximum == -np.inf:
        return -np.inf
    return maximum + np.log(np.exp(values - maximum).sum())


@njit(cache=True)
def forward_loglik(log_emissions, transition_indices, log_transition_powers, log_initial):
    """Compute sequence log-likelihood with an indexed transition matrix per frame."""
    n_frames, n_states = log_emissions.shape
    alpha = log_initial + log_emissions[0]
    for t in range(1, n_frames):
        next_alpha = np.empty(n_states)
        for state in range(n_states):
            terms = alpha + log_transition_powers[transition_indices[t], :, state]
            next_alpha[state] = _logsumexp(terms) + log_emissions[t, state]
        alpha = next_alpha
    return _logsumexp(alpha)


@njit(cache=True)
def viterbi(log_emissions, transition_indices, log_transition_powers, log_initial):
    """Decode the most likely state path with an indexed transition matrix per frame."""
    n_frames, n_states = log_emissions.shape
    scores = np.empty((n_frames, n_states))
    backpointers = np.zeros((n_frames, n_states), dtype=np.int64)
    scores[0] = log_initial + log_emissions[0]

    for t in range(1, n_frames):
        for state in range(n_states):
            candidates = (
                scores[t - 1]
                + log_transition_powers[transition_indices[t], :, state]
            )
            previous_state = np.argmax(candidates)
            scores[t, state] = candidates[previous_state] + log_emissions[t, state]
            backpointers[t, state] = previous_state

    states = np.zeros(n_frames, dtype=np.int64)
    states[-1] = np.argmax(scores[-1])
    for t in range(n_frames - 2, -1, -1):
        states[t] = backpointers[t + 1, states[t + 1]]
    return states
