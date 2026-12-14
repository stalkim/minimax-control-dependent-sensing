"""SISO cyclic sensing/steering and finite certificates from the manuscript.

The formulas are exact finite-dimensional identities; their implementation uses
double precision, not interval or rational arithmetic.  Radius computations
enumerate every vertex of the scalar-error box (no sampled maximization).
The controller receives measurements only, never simulator state.
"""

from dataclasses import dataclass
from itertools import product
from typing import NamedTuple
import warnings

import numpy as np
from scipy import linalg


class RadiusResult(NamedTuple):
    radius: float
    phase: int
    vertex: np.ndarray


class InputBounds(NamedTuple):
    I0: float
    Ir: float

    def admissible(self, U):
        """No numerical tolerance or unreported clipping expands the budget."""
        U = _nonnegative(U, "U")
        return max(self.I0, self.Ir) <= U


@dataclass(frozen=True)
class LowerBoundResult:
    bound: float
    eigenvalue: float
    eigenvector: np.ndarray
    kappa_b: float
    sensitivity: float
    complex_unstable: bool
    defective: bool


def _nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _parameters(alpha, epsilon, delta, gamma):
    alpha = _nonnegative(alpha, "alpha")
    epsilon = _nonnegative(epsilon, "epsilon")
    delta = _nonnegative(delta, "delta")
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    sigma = delta + gamma * alpha
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("delta + gamma * alpha must be finite and positive")
    return alpha, epsilon, delta, gamma, sigma


def _model(A, b, c):
    raw = [np.asarray(value) for value in (A, b, c)]
    if any(np.iscomplexobj(value) for value in raw):
        raise ValueError("A, b and c must be real")
    A, b, c = [np.array(value, dtype=float, copy=True) for value in raw]
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not A.shape[0]:
        raise ValueError("A must be a nonempty square matrix")
    n = A.shape[0]
    if b.shape not in ((n,), (n, 1)) or c.shape not in ((n,), (n, 1)):
        raise ValueError("b and c must be SISO vectors of length n")
    b, c = b.reshape(n), c.reshape(n)
    if any(not np.all(np.isfinite(value)) for value in (A, b, c)):
        raise ValueError("A, b and c must be finite")
    return A, b, c


@dataclass(frozen=True)
class BlockMaps:
    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    H: int
    P: np.ndarray
    z: np.ndarray
    T: np.ndarray
    O: np.ndarray
    O_inv: np.ndarray
    Gamma: np.ndarray
    Gamma_right: np.ndarray
    Ss: np.ndarray
    Sa: np.ndarray
    Se: np.ndarray
    h: np.ndarray
    Q: float
    L: float
    vertices: np.ndarray
    noise_maps: np.ndarray

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def N(self):
        return self.n + self.H

    def radius(self, alpha, epsilon, delta, gamma=1.0):
        """Return exact-vertex cyclic radius, attaining phase and +/-1 vertex.

        The first n vertex entries are previous-block probe errors; the last n
        are current-block errors.  This is a fixed-policy radius, not the
        all-policy minimax constant.  Input admissibility is a separate check.
        """
        alpha, epsilon, _, _, sigma = _parameters(alpha, epsilon, delta, gamma)
        states = alpha * self.z[:self.N, None, :] + (epsilon / sigma) * np.einsum(
            "inj,vj->ivn", self.noise_maps, self.vertices
        )
        norms = np.linalg.norm(states, axis=2)
        phase, vertex_index = np.unravel_index(np.argmax(norms), norms.shape)
        return RadiusResult(float(norms[phase, vertex_index]), int(phase),
                            self.vertices[vertex_index].copy())

    def input_bounds(self, X, alpha, epsilon, delta, gamma=1.0):
        """Startup Euclidean-ball and recurrent scalar-error-box input maxima."""
        X = _nonnegative(X, "X")
        alpha, epsilon, _, _, sigma = _parameters(alpha, epsilon, delta, gamma)
        kx = np.linalg.norm(self.Ss, axis=1)
        ka = np.abs(self.Sa)
        k0 = np.sum(np.abs(self.Se), axis=1)
        kr = np.sum(np.abs(np.column_stack((self.Ss @ self.T[-1], self.Se))),
                    axis=1)
        I0 = max(alpha, float(np.max(X * kx + alpha * ka + epsilon / sigma * k0)))
        Ir = max(alpha, float(np.max(alpha * ka + epsilon / sigma * kr)))
        return InputBounds(I0, Ir)

    def bound_optimal_alpha(self, epsilon, delta, gamma=1.0):
        """Minimize Q*alpha + L*epsilon/(delta+gamma*alpha), not exact radius.

        The returned zero for epsilon=delta=0 is only a limiting minimizer;
        no reconstructing cyclic policy exists at zero sensing gain.
        """
        epsilon = _nonnegative(epsilon, "epsilon")
        delta = _nonnegative(delta, "delta")
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if self.Q <= 0:
            raise ValueError("Q must be positive for a finite bound-optimal probe")
        return max(0.0, float(np.sqrt(self.L * epsilon / (self.Q * gamma))
                              - delta / gamma))

    def upper_bound(self, alpha, epsilon, delta, gamma=1.0):
        alpha, epsilon, _, _, sigma = _parameters(alpha, epsilon, delta, gamma)
        return self.Q * alpha + self.L * epsilon / sigma


def build_maps(A, b, c, H):
    """Build the manuscript's P_i,z_i,T_i and command maps for 1 <= n <= 4.

    H >= n, controllability and observability are checked numerically.  All
    2**(2*n) noise vertices are retained.  The right inverse is minimum norm.
    """
    A, b, c = _model(A, b, c)
    n = len(b)
    if n > 4:
        raise ValueError("full vertex enumeration is restricted to n <= 4")
    if isinstance(H, (bool, np.bool_)) or int(H) != H or H < n:
        raise ValueError("H must be an integer at least n")
    H, N = int(H), n + int(H)
    powers = np.stack([np.linalg.matrix_power(A, i) for i in range(N + 1)])
    O = np.stack([c @ powers[i] for i in range(n)])
    Gamma = np.column_stack([powers[H - 1 - j] @ b for j in range(H)])
    if np.linalg.matrix_rank(O) != n:
        raise ValueError("(A,c) is not numerically observable")
    if np.linalg.matrix_rank(Gamma) != n:
        raise ValueError("(A,b) is not numerically controllable for H")
    O_inv = linalg.solve(O, np.eye(n))
    Gamma_right = linalg.pinv(Gamma)
    h = np.zeros((n + 1, n))
    for i in range(n):
        h[i + 1] = A @ h[i] + b
    P, T = np.zeros((N + 1, n, n)), np.zeros((N + 1, n, n))
    z = np.zeros((N + 1, n))
    P[:n], z[:n] = powers[:n], h[:n]
    for j in range(H + 1):
        partial = np.zeros((n, H))
        for ell in range(j):
            partial[:, ell] = powers[j - 1 - ell] @ b
        F = partial @ Gamma_right @ powers[H]
        P[n + j] = (powers[j] - F) @ powers[n]
        z[n + j] = (powers[j] - F) @ h[n]
        T[n + j] = -F @ powers[n] @ O_inv
    # Enforce the algebraic identities at N, avoiding cancellation residuals.
    P[-1], z[-1] = 0.0, 0.0
    T[-1] = -powers[N] @ O_inv
    Ss = -Gamma_right @ powers[N]
    Sa = -Gamma_right @ powers[H] @ h[n]
    Se = Ss @ O_inv
    vertices = np.array(list(product((-1.0, 1.0), repeat=2 * n)))
    noise_maps = np.concatenate((P[:N] @ T[-1], T[:N]), axis=2)
    Q = float(np.max(np.linalg.norm(z[:N], axis=1)))
    noise_states = np.einsum("inj,vj->ivn", noise_maps, vertices)
    L = float(np.max(np.linalg.norm(noise_states, axis=2)))
    return BlockMaps(A, b, c, H, P, z, T, O, O_inv, Gamma, Gamma_right,
                     Ss, Sa, Se, h, Q, L, vertices, noise_maps)


def all_policy_lower_bound(A, b, c, epsilon, delta, gamma=1.0):
    """Quadratic-root lower bound using the largest real eigenvalue > 1.

    This does not extend the theorem to a purely complex unstable spectrum.
    Complex unstable modes and a numerically defective eigenbasis are flagged
    in both the result and a warning.  A real eigenpair remains valid for a
    defective matrix, but does not certify claims about its generalized modes.
    """
    A, b, c = _model(A, b, c)
    epsilon = _nonnegative(epsilon, "epsilon")
    delta = _nonnegative(delta, "delta")
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0:
        raise ValueError("b must be nonzero")
    values, vectors = linalg.eig(A)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(values))))
    real = np.abs(values.imag) <= tol
    complex_unstable = bool(np.any((~real) & (np.abs(values) > 1.0 + tol)))
    defective = bool(np.linalg.matrix_rank(vectors) < len(b))
    if complex_unstable:
        warnings.warn("Complex unstable modes are present; the lower bound uses only a real mode.",
                      RuntimeWarning, stacklevel=2)
    if defective:
        warnings.warn("Numerically defective eigenbasis; only a real eigenpair is used.",
                      RuntimeWarning, stacklevel=2)
    eligible = values.real[real & (values.real > 1.0 + tol)]
    if not eligible.size:
        raise ValueError("the theorem requires a real eigenvalue lambda > 1")
    eigenvalue = float(np.max(eligible))
    # A deterministic direction in the selected eigenspace: project the first
    # coordinate axis with nonzero projection onto the SVD nullspace.
    _, singular_values, vh = linalg.svd(A - eigenvalue * np.eye(len(b)))
    null = vh[singular_values <= tol].T
    if not null.shape[1]:
        raise ValueError("could not resolve the selected real eigenspace")
    projector = null @ null.T
    for column in projector.T:
        if np.linalg.norm(column) > tol:
            v = column / np.linalg.norm(column)
            break
    else:
        raise ValueError("could not normalize the selected eigenvector")
    pivot = int(np.argmax(np.abs(v)))
    if v[pivot] < 0:
        v = -v
    sensitivity = float(abs(c @ v))
    if sensitivity <= np.finfo(float).eps * max(1.0, np.linalg.norm(c)):
        raise ValueError("chosen unstable mode is not observable through c")
    kappa_b = (1.0 + float(np.linalg.norm(A, 2))) / b_norm
    d = eigenvalue * epsilon / sensitivity
    bound = 0.0 if epsilon == 0 else 2.0 * d / (
        delta + np.sqrt(delta * delta + 4.0 * gamma * kappa_b * d))
    return LowerBoundResult(float(bound), eigenvalue, v, kappa_b, sensitivity,
                            complex_unstable, defective)


class CyclicController:
    """Causal n-probe/H-steering controller with no truth input and no clipping.

    Call command() before observe(y) on every sample; y is measured at the
    current (pre-transition) state with the commanded sensing gain.  observe
    advances the controller's clock.  Steering observations are ignored.
    The experiment must check the input certificates/budget externally.
    """

    def __init__(self, maps, alpha, delta, gamma=1.0):
        self.maps = maps
        self.alpha, _, self.delta, self.gamma, self.sigma = _parameters(
            alpha, 0.0, delta, gamma)
        self.reset()

    def reset(self):
        self.time = 0
        self._record = []
        self._steering = None
        self._awaiting_observation = False
        self._pending_command = None
        self._nominal_estimate = None
        self.last_start_estimate = None

    @property
    def phase(self):
        return self.time % self.maps.N

    @property
    def block(self):
        return self.time // self.maps.N

    @property
    def nominal_estimate(self):
        """Estimate at the next command time; None before first reconstruction."""
        return None if self._nominal_estimate is None else self._nominal_estimate.copy()

    def command(self):
        if not self._awaiting_observation:
            if self.phase < self.maps.n:
                value = self.alpha
            else:
                value = self._steering[self.phase - self.maps.n]
            self._pending_command = float(value)
            self._awaiting_observation = True
        return self._pending_command

    def observe(self, y):
        if not self._awaiting_observation:
            raise RuntimeError("command() must precede observe(y)")
        phase, maps = self.phase, self.maps
        if phase < maps.n:
            y = float(y)
            if not np.isfinite(y):
                raise ValueError("probe observation must be finite")
            self._record.append(y)
        if phase == maps.n - 1:
            forced = self.sigma * self.alpha * (maps.h[:maps.n] @ maps.c)
            estimate = maps.O_inv @ (np.asarray(self._record) - forced) / self.sigma
            self.last_start_estimate = estimate.copy()
            self._steering = maps.Ss @ estimate + self.alpha * maps.Sa
            self._nominal_estimate = maps.P[maps.n] @ estimate + self.alpha * maps.h[maps.n]
        elif self._nominal_estimate is not None:
            self._nominal_estimate = (maps.A @ self._nominal_estimate
                                      + maps.b * self._pending_command)
        self.time += 1
        self._awaiting_observation = False
        self._pending_command = None
        if self.phase == 0:
            self._record = []
            self._steering = None
