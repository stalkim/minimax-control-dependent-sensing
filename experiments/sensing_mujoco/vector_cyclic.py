"""Cyclic sensing and steering with one Euclidean error ball per sample."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import linalg


class InputBounds(NamedTuple):
    I0: float
    Ir: float

    def admissible(self, U):
        return max(self.I0, self.Ir) <= U


def _probe_gain(alpha, delta):
    gain = delta + alpha
    if not (alpha >= 0 and delta >= 0 and 0 < gain < np.inf):
        raise ValueError("A probe requires a finite, positive sensing gain")
    return gain


def _row_product_ball_support(rows, d):
    return np.linalg.norm(rows.reshape(rows.shape[0], -1, d), axis=2).sum(axis=1)


@dataclass(frozen=True)
class FeasibleWitness:
    """The two probe blocks attain this radius when repeated on the linear model."""

    phase: int
    vector: np.ndarray
    radius_feasible: float
    converged: bool


@dataclass(frozen=True)
class BlockMaps:
    A: np.ndarray
    b: np.ndarray
    C: np.ndarray
    H: int
    P: np.ndarray
    z: np.ndarray
    T: np.ndarray
    observability: np.ndarray
    observability_pinv: np.ndarray
    Gamma: np.ndarray
    Gamma_right: np.ndarray
    Ss: np.ndarray
    Sa: np.ndarray
    h: np.ndarray
    Q: float
    L: float
    noise_maps: np.ndarray
    kx: np.ndarray
    ka: np.ndarray
    k0: np.ndarray
    kr: np.ndarray

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def d(self):
        return self.C.shape[0]

    @property
    def N(self):
        return self.n + self.H

    def input_bounds(self, X, alpha, epsilon, delta):
        """Exact command bounds over independent error balls at each sample."""
        sigma = _probe_gain(alpha, delta)
        first = X * self.kx + alpha * self.ka + epsilon / sigma * self.k0
        recurrent = alpha * self.ka + epsilon / sigma * self.kr
        return InputBounds(max(alpha, float(first.max())), max(alpha, float(recurrent.max())))

    def bound_optimal_alpha(self, epsilon, delta):
        """Minimize the upper bound for the sensor gain delta + alpha."""
        return max(0.0, float(np.sqrt(self.L * epsilon / self.Q) - delta))

    def upper_bound(self, alpha, epsilon, delta):
        """Uniform bound on the recurrent state norm."""
        sigma = _probe_gain(alpha, delta)
        return self.Q * alpha + self.L * epsilon / sigma

    def feasible_witness(self, alpha, epsilon, delta, max_iterations=40, tolerance=1e-10):
        """Alternate the unit state direction and the supporting errors.

        Try signed axes, the diagonal and the forced response at each phase.
        The largest observed norm is a feasible lower bound for this controller.
        """
        sigma = _probe_gain(alpha, delta)
        if max_iterations < 1:
            raise ValueError("At least one iteration is required")
        base_starts = list(np.eye(self.n)) + list(-np.eye(self.n))
        base_starts.append(np.ones(self.n) / np.sqrt(self.n))
        best = None
        # A small inward margin keeps rounded block norms inside the unit ball.
        inward = 1.0 - 8.0 * np.finfo(float).eps
        for phase, M in enumerate(self.noise_maps):
            starts = base_starts.copy()
            z_norm = np.linalg.norm(self.z[phase])
            if z_norm > 0:
                starts.append(self.z[phase] / z_norm)
            forced = alpha * self.z[phase]
            for start in starts:
                w = start.copy()
                run_radius = -1.0
                converged = False
                for _ in range(max_iterations):
                    blocks = (M.T @ w).reshape(2 * self.n, self.d)
                    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
                    errors = inward * np.divide(
                        blocks, norms, out=np.zeros_like(blocks), where=norms > 0
                    )
                    vector = errors.reshape(-1)
                    state = forced + (epsilon / sigma) * (M @ vector)
                    radius = float(np.linalg.norm(state))
                    if radius > run_radius:
                        run_radius, run_vector = radius, vector.copy()
                    next_w = state / radius if radius > 0 else w
                    if np.linalg.norm(next_w - w) <= tolerance:
                        converged = True
                        break
                    w = next_w
                if best is None or run_radius > best.radius_feasible:
                    best = FeasibleWitness(phase, run_vector, run_radius, converged)
        return best


def build_maps(A, b, C, H):
    """Build the n-probe/H-steering state and command maps.

    Each group of d columns in the noise map corresponds to a single sample.
    """
    A, b, C = (np.asarray(m, dtype=float) for m in (A, b, C))
    n, d = len(b), C.shape[0]
    if A.shape != (n, n) or b.shape != (n,) or C.shape != (d, n) or H < n:
        raise ValueError("Expected A(n,n), b(n,), C(d,n) and H >= n")
    N = n + H
    powers = np.stack([np.linalg.matrix_power(A, i) for i in range(N + 1)])
    observability = np.vstack([C @ powers[i] for i in range(n)])
    Gamma = np.column_stack([powers[H - 1 - j] @ b for j in range(H)])
    if np.linalg.matrix_rank(observability) != n:
        raise ValueError("(A,C) is not numerically observable")
    if np.linalg.matrix_rank(Gamma) != n:
        raise ValueError("(A,b) is not numerically controllable for H")
    observability_pinv, Gamma_right = linalg.pinv(observability), linalg.pinv(Gamma)

    # The first n commands are constant, so h gives the forced response at unit gain.
    h = np.zeros((n + 1, n))
    for i in range(n):
        h[i + 1] = A @ h[i] + b
    P = np.zeros((N + 1, n, n))
    T = np.zeros((N + 1, n, n * d))
    z = np.zeros((N + 1, n))
    P[:n], z[:n] = powers[:n], h[:n]

    # After the probes, steer from the reconstructed state.
    for j in range(H):
        partial = np.zeros((n, H))
        for ell in range(j):
            partial[:, ell] = powers[j - 1 - ell] @ b
        F = partial @ Gamma_right @ powers[H]
        P[n + j] = (powers[j] - F) @ powers[n]
        z[n + j] = (powers[j] - F) @ h[n]
        T[n + j] = -F @ powers[n] @ observability_pinv

    # Exact cancellation removes the starting state at the block boundary.
    T[-1] = -powers[N] @ observability_pinv
    Ss = -Gamma_right @ powers[N]
    Sa = -Gamma_right @ powers[H] @ h[n]
    Se = Ss @ observability_pinv

    # Only the previous and current observation errors contribute after startup.
    noise_maps = np.concatenate((P[:N] @ T[-1], T[:N]), axis=2)
    phase_noise_bounds = np.array(
        [
            sum(np.linalg.norm(M[:, j * d : (j + 1) * d], 2) for j in range(2 * n))
            for M in noise_maps
        ]
    )
    Q, L = float(np.linalg.norm(z[:N], axis=1).max()), float(phase_noise_bounds.max())
    kx, ka = np.linalg.norm(Ss, axis=1), np.abs(Sa)
    k0 = _row_product_ball_support(Se, d)
    kr = _row_product_ball_support(np.column_stack((Ss @ T[-1], Se)), d)
    return BlockMaps(
        A,
        b,
        C,
        H,
        P,
        z,
        T,
        observability,
        observability_pinv,
        Gamma,
        Gamma_right,
        Ss,
        Sa,
        h,
        Q,
        L,
        noise_maps,
        kx,
        ka,
        k0,
        kr,
    )


def all_policy_curve(design, epsilon, delta):
    """Minimax lower bound for the single unstable real mode.

    The controller must commit to the current input before seeing the
    measurement. The last indistinguishable states propagate for two steps.
    """
    A, b, C = (np.asarray(design[key]) for key in ("A", "b", "C"))
    vals, vecs = np.linalg.eig(A)
    eligible = np.flatnonzero((np.abs(vals.imag) < 1e-12) & (vals.real > 1 + 1e-9))
    if len(eligible) != 1:
        raise ValueError("Expected one real unstable eigenvalue")
    idx = eligible[0]
    lam, v = vals[idx].real, vecs[:, idx].real
    sensitivity = np.linalg.norm(C @ v) / np.linalg.norm(v)
    kappa = (1 + np.linalg.norm(A, 2)) / np.linalg.norm(b)
    q = lam**2 * np.asarray(epsilon) / sensitivity
    return 2 * q / (delta + np.sqrt(delta**2 + 4 * kappa * q))


class CyclicController:
    """Collect n measurements, then apply H commands planned from that record."""

    def __init__(self, maps, alpha, delta):
        self.maps = maps
        self.alpha = alpha
        self.sigma = _probe_gain(alpha, delta)
        self.phase = 0
        self._record = np.empty((maps.n, maps.d))
        self._forced = self.sigma * alpha * (maps.h[: maps.n] @ maps.C.T).ravel()
        self._awaiting_observation = False

    def command(self):
        self._awaiting_observation = True
        if self.phase < self.maps.n:
            return float(self.alpha)
        return float(self._steering[self.phase - self.maps.n])

    def observe(self, y):
        if not self._awaiting_observation:
            raise RuntimeError("command() must precede observe(y)")
        maps = self.maps
        if self.phase < maps.n:
            self._record[self.phase] = y
        if self.phase == maps.n - 1:
            estimate = maps.observability_pinv @ (self._record.ravel() - self._forced) / self.sigma
            self._steering = maps.Ss @ estimate + self.alpha * maps.Sa
        self.phase = (self.phase + 1) % maps.N
        self._awaiting_observation = False
