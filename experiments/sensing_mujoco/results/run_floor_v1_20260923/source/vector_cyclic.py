"""Single-input/vector-output cyclic certificates with per-sample error balls.

The model is x+=Ax+bu, y=(delta+gamma*u) Cx+e, ||e||_2<=epsilon
at each sample.  Stacked probe errors are a PRODUCT of n Euclidean balls,
not a componentwise box.  Radius bounds are sufficient, not exact radii.
All matrix computations use floating-point arithmetic.
"""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import linalg

try:
    from .cyclic import (CyclicController as _ScalarController, InputBounds,
                         LowerBoundResult, _model, _nonnegative, _parameters)
except ImportError:
    from cyclic import (CyclicController as _ScalarController, InputBounds,
                        LowerBoundResult, _model, _nonnegative, _parameters)


def _vector_model(A, b, C):
    raw_A = np.asarray(A)
    if raw_A.ndim != 2:
        raise ValueError("A must be square")
    A, b, _ = _model(A, b, np.zeros(raw_A.shape[0]))
    if np.iscomplexobj(C):
        raise ValueError("C must be real")
    C = np.array(C, dtype=float, copy=True)
    if C.ndim == 1:
        C = C[None, :]
    if C.ndim != 2 or C.shape[1] != len(b) or C.shape[0] < 1:
        raise ValueError("C must have shape (d,n) with d >= 1")
    if not np.all(np.isfinite(C)):
        raise ValueError("C must be finite")
    return A, b, C


def _row_product_ball_support(rows, d):
    return np.linalg.norm(rows.reshape(rows.shape[0], -1, d), axis=2).sum(axis=1)


@dataclass(frozen=True)
class FeasibleWitness:
    """A feasible policy-radius LOWER witness, not a global maximizer.

    ``vector.reshape(2,n,d)`` contains unit-ball errors for the previous and
    current blocks, respectively.  Multiply by epsilon before applying them.
    ``converged`` describes only the winning start's direction iteration.
    """

    phase: int
    vector: np.ndarray
    radius_feasible: float
    converged: bool
    iterations: int
    winning_start: int
    starts_evaluated: int
    total_iterations: int


@dataclass(frozen=True)
class BlockMaps:
    A: np.ndarray
    b: np.ndarray
    C: np.ndarray
    H: int
    P: np.ndarray
    z: np.ndarray
    T: np.ndarray
    O: np.ndarray
    O_dagger: np.ndarray
    Gamma: np.ndarray
    Gamma_right: np.ndarray
    Ss: np.ndarray
    Sa: np.ndarray
    Se: np.ndarray
    h: np.ndarray
    Q: float
    L: float
    noise_maps: np.ndarray
    phase_noise_bounds: np.ndarray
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

    def input_bounds(self, X, alpha, epsilon, delta, gamma=1.0):
        """Exact command-row supports; conditional on the declared error balls."""
        X = _nonnegative(X, "X")
        alpha, epsilon, _, _, sigma = _parameters(alpha, epsilon, delta, gamma)
        first = X * self.kx + alpha * self.ka + epsilon / sigma * self.k0
        recurrent = alpha * self.ka + epsilon / sigma * self.kr
        return InputBounds(max(alpha, float(first.max())),
                           max(alpha, float(recurrent.max())))

    def bound_optimal_alpha(self, epsilon, delta, gamma=1.0):
        """Minimize this sufficient Q/L upper bound, not an exact policy radius."""
        epsilon = _nonnegative(epsilon, "epsilon")
        delta = _nonnegative(delta, "delta")
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if self.Q <= 0:
            raise ValueError("Q must be positive")
        return max(0.0, float(np.sqrt(self.L * epsilon / (self.Q * gamma)) - delta / gamma))

    def upper_bound(self, alpha, epsilon, delta, gamma=1.0):
        """Uniform recurrent-state norm bound; not an exact radius API."""
        alpha, epsilon, _, _, sigma = _parameters(alpha, epsilon, delta, gamma)
        return self.Q * alpha + self.L * epsilon / sigma

    def feasible_witness(self, alpha, epsilon, delta, gamma=1.0,
                         max_iterations=40, tolerance=1e-10):
        """Search deterministically for an attainable recurrent-state norm.

        For each phase, start the unit state direction at +/- coordinate axes,
        normalized ones, and normalized z_i when nonzero.  Alternate each
        error block's support direction with the resulting state direction.
        Every candidate is feasible; neither convergence nor multistart
        establishes a global maximum.  The largest evaluated norm is retained.

        Alternating the returned previous/current probe-error blocks attains
        this norm at the returned phase in every odd block after startup for
        the exact linear plant.  Set all steering errors to zero.  This gives
        a LOWER witness for the policy radius, not an all-policy lower bound.
        Input admissibility must still be checked with input_bounds().
        """
        alpha, epsilon, _, _, sigma = _parameters(alpha, epsilon, delta, gamma)
        if (isinstance(max_iterations, (bool, np.bool_))
                or int(max_iterations) != max_iterations or max_iterations < 1):
            raise ValueError("max_iterations must be a positive integer")
        max_iterations = int(max_iterations)
        tolerance = float(tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        base_starts = list(np.eye(self.n)) + list(-np.eye(self.n))
        base_starts.append(np.ones(self.n) / np.sqrt(self.n))
        best_radius, best = -1.0, None
        starts_evaluated, total_iterations = 0, 0
        # A small inward margin keeps rounded block norms inside the unit ball.
        inward = 1.0 - 8.0 * np.finfo(float).eps
        for phase, M in enumerate(self.noise_maps):
            starts = base_starts.copy()
            z_norm = np.linalg.norm(self.z[phase])
            if z_norm > 0:
                starts.append(self.z[phase] / z_norm)
            forced = alpha * self.z[phase]
            for start_index, start in enumerate(starts):
                starts_evaluated += 1
                w = start.copy()
                run_radius, run_vector = -1.0, None
                converged = False
                for iteration in range(1, max_iterations + 1):
                    total_iterations += 1
                    blocks = (M.T @ w).reshape(2 * self.n, self.d)
                    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
                    errors = inward * np.divide(blocks, norms, out=np.zeros_like(blocks),
                                                 where=norms > 0)
                    vector = errors.reshape(-1)
                    state = forced + (epsilon / sigma) * (M @ vector)
                    radius = float(np.linalg.norm(state))
                    if radius > run_radius:
                        run_radius, run_vector = radius, vector.copy()
                    if radius == 0:
                        converged = True
                        break
                    next_w = state / radius
                    if np.linalg.norm(next_w - w) <= tolerance:
                        converged = True
                        break
                    w = next_w
                if run_radius > best_radius:
                    best_radius = run_radius
                    best = (phase, run_vector, converged, iteration, start_index)
        phase, vector, converged, iterations, winning_start = best
        return FeasibleWitness(phase, vector, best_radius, converged, iterations,
                               winning_start, starts_evaluated, total_iterations)


def build_maps(A, b, C, H):
    """Build n-probe/H-steering maps for any observable vector output.

    O has n*d rows; T_i has n*d columns.  Within a stacked error vector,
    consecutive d entries belong to one sample.  L uses the triangle bound
    max_i sum_s ||[P_i T_N,T_i]_{sample s}||_2 over 2*n error balls.
    """
    A, b, C = _vector_model(A, b, C)
    n, d = len(b), C.shape[0]
    if isinstance(H, (bool, np.bool_)) or int(H) != H or H < n:
        raise ValueError("H must be an integer at least n")
    H, N = int(H), n + int(H)
    powers = np.stack([np.linalg.matrix_power(A, i) for i in range(N + 1)])
    O = np.vstack([C @ powers[i] for i in range(n)])
    Gamma = np.column_stack([powers[H - 1 - j] @ b for j in range(H)])
    if np.linalg.matrix_rank(O) != n:
        raise ValueError("(A,C) is not numerically observable")
    if np.linalg.matrix_rank(Gamma) != n:
        raise ValueError("(A,b) is not numerically controllable for H")
    O_dagger, Gamma_right = linalg.pinv(O), linalg.pinv(Gamma)
    h = np.zeros((n + 1, n))
    for i in range(n):
        h[i + 1] = A @ h[i] + b
    P = np.zeros((N + 1, n, n))
    T = np.zeros((N + 1, n, n * d))
    z = np.zeros((N + 1, n))
    P[:n], z[:n] = powers[:n], h[:n]
    for j in range(H + 1):
        partial = np.zeros((n, H))
        for ell in range(j):
            partial[:, ell] = powers[j - 1 - ell] @ b
        F = partial @ Gamma_right @ powers[H]
        P[n + j] = (powers[j] - F) @ powers[n]
        z[n + j] = (powers[j] - F) @ h[n]
        T[n + j] = -F @ powers[n] @ O_dagger
    P[-1], z[-1] = 0.0, 0.0
    T[-1] = -powers[N] @ O_dagger
    Ss = -Gamma_right @ powers[N]
    Sa = -Gamma_right @ powers[H] @ h[n]
    Se = Ss @ O_dagger
    noise_maps = np.concatenate((P[:N] @ T[-1], T[:N]), axis=2)
    phase_noise_bounds = np.array([
        sum(np.linalg.norm(M[:, j * d:(j + 1) * d], 2) for j in range(2 * n))
        for M in noise_maps
    ])
    Q, L = float(np.linalg.norm(z[:N], axis=1).max()), float(phase_noise_bounds.max())
    kx, ka = np.linalg.norm(Ss, axis=1), np.abs(Sa)
    k0 = _row_product_ball_support(Se, d)
    kr = _row_product_ball_support(np.column_stack((Ss @ T[-1], Se)), d)
    return BlockMaps(A, b, C, H, P, z, T, O, O_dagger, Gamma, Gamma_right,
                     Ss, Sa, Se, h, Q, L, noise_maps, phase_noise_bounds, kx, ka, k0, kr)


def all_policy_lower_bound(A, b, C, epsilon, delta, gamma=1.0):
    """Sensitivity-lemma quadratic root with ||C v||_2 instead of |c' v|.

    Requires a real unit eigenpair lambda>1 and a positive unknown initial
    radius.  Defective/complex modes are flagged, not silently generalized.
    """
    A, b, C = _vector_model(A, b, C)
    epsilon, delta = _nonnegative(epsilon, "epsilon"), _nonnegative(delta, "delta")
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0 or np.linalg.norm(b) == 0:
        raise ValueError("gamma must be finite and positive; b must be nonzero")
    values, vectors = linalg.eig(A)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(values))))
    real = np.abs(values.imag) <= tol
    complex_unstable = bool(np.any((~real) & (np.abs(values) > 1.0 + tol)))
    defective = bool(np.linalg.matrix_rank(vectors) < len(b))
    if complex_unstable:
        warnings.warn("Complex unstable modes present; only a real mode enters the bound.",
                      RuntimeWarning, stacklevel=2)
    if defective:
        warnings.warn("Numerically defective eigenbasis; only a real eigenpair enters the bound.",
                      RuntimeWarning, stacklevel=2)
    eligible = values.real[real & (values.real > 1.0 + tol)]
    if not eligible.size:
        raise ValueError("the theorem requires a real eigenvalue lambda > 1")
    eigenvalue = float(np.max(eligible))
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
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    sensitivity = float(np.linalg.norm(C @ v))
    if sensitivity <= np.finfo(float).eps * max(1.0, np.linalg.norm(C)):
        raise ValueError("chosen unstable mode is not observable through C")
    kappa_b = (1.0 + float(np.linalg.norm(A, 2))) / float(np.linalg.norm(b))
    q = eigenvalue * epsilon / sensitivity
    bound = 0.0 if epsilon == 0 else 2 * q / (
        delta + np.sqrt(delta * delta + 4 * gamma * kappa_b * q))
    return LowerBoundResult(float(bound), eigenvalue, v, kappa_b, sensitivity,
                            complex_unstable, defective)


class CyclicController(_ScalarController):
    """Same causal command/reset interface; observe takes a d-vector.

    The inherited command() uses only the committed steering sequence.  There
    is no truth argument or clipping; every steering observation is ignored.
    """

    def observe(self, y):
        if not self._awaiting_observation:
            raise RuntimeError("command() must precede observe(y)")
        phase, maps = self.phase, self.maps
        if phase < maps.n:
            y = np.asarray(y, dtype=float)
            if y.shape != (maps.d,) or not np.all(np.isfinite(y)):
                raise ValueError(f"probe observation must be finite with shape ({maps.d},)")
            self._record.append(y.copy())
        if phase == maps.n - 1:
            forced = self.sigma * self.alpha * (maps.h[:maps.n] @ maps.C.T).reshape(-1)
            record = np.asarray(self._record).reshape(-1)
            estimate = maps.O_dagger @ (record - forced) / self.sigma
            self.last_start_estimate = estimate.copy()
            self._steering = maps.Ss @ estimate + self.alpha * maps.Sa
            self._nominal_estimate = maps.P[maps.n] @ estimate + self.alpha * maps.h[maps.n]
        elif self._nominal_estimate is not None:
            self._nominal_estimate = maps.A @ self._nominal_estimate + maps.b * self._pending_command
        self.time += 1
        self._awaiting_observation = False
        self._pending_command = None
        if self.phase == 0:
            self._record = []
            self._steering = None
