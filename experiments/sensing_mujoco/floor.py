"""Observer feedback with a positive minimum input magnitude."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are


def gains(A, b, C, input_weight=1.0, observer_weight=1.0):
    """Solve the state-feedback Riccati equation and its observer dual."""
    Q = np.eye(len(b))
    R = np.array([[input_weight]])
    V = observer_weight * np.eye(C.shape[0])
    b = b[:, None]
    P = solve_discrete_are(A, b, Q, R)
    S = solve_discrete_are(A.T, C.T, Q, V)
    K = -np.linalg.solve(R + b.T @ P @ b, b.T @ P @ A)
    L = np.linalg.solve(V + C @ S @ C.T, C @ S @ A.T).T
    return K, L


@dataclass(frozen=True)
class Certificate:
    gains_x: np.ndarray
    gains_v: np.ndarray
    initial_x: float
    initial_v: float
    block: int
    theta: float
    terms: int
    tails_x: np.ndarray
    tails_v: np.ndarray

    def robust(self, a=0.0, beta=0.0):
        """Close the small-gain bound for state and input dependent residuals."""
        ax, bx, cx = self.gains_x
        av, bv, cv = self.gains_v
        rho = a * cx + beta * cv
        if min(a, beta) < 0 or rho >= 1:
            raise ValueError("The residual violates the small-gain condition")
        ha = a * ax + beta * (av + 1)
        hb = a * bx + beta * bv
        init = a * self.initial_x + beta * self.initial_v
        return {
            "rho": float(rho),
            "x_alpha": float(ax + cx * ha / (1 - rho)),
            "x_noise": float(bx + cx * hb / (1 - rho)),
            "x_w": float(cx / (1 - rho)),
            "v_alpha": float(av + cv * ha / (1 - rho)),
            "v_noise": float(bv + cv * hb / (1 - rho)),
            "v_w": float(cv / (1 - rho)),
            "initial_x": float(self.initial_x + cx * init / (1 - rho)),
            "initial_v": float(self.initial_v + cv * init / (1 - rho)),
        }

    def bounds(self, X, alpha, epsilon, w=0.0, a=0.0, beta=0.0):
        if alpha <= 0 or min(X, epsilon, w) < 0:
            raise ValueError("The input floor must be positive and the error budgets nonnegative")
        r = self.robust(a, beta)
        radius = r["x_alpha"] * alpha + r["x_noise"] * epsilon / alpha + r["x_w"] * w
        v = r["v_alpha"] * alpha + r["v_noise"] * epsilon / alpha + r["v_w"] * w
        return {
            "radius": float(radius),
            "all_state": float(r["initial_x"] * X + radius),
            "all_input": float(max(alpha, r["initial_v"] * X + v)),
            "asymptotic_input": float(max(alpha, v)),
        }


def certificate(A, b, C, K, L, max_terms=4096):
    """Sum the impulse responses and bound their tails in contracting blocks."""
    n = len(b)
    BK = np.outer(b, K.ravel())
    F = np.block([[A + BK, -BK], [np.zeros((n, n)), A - L @ C]])
    if np.max(np.abs(np.linalg.eigvals(F))) >= 1:
        raise ValueError("The augmented closed-loop matrix must be Schur")

    powers = [np.eye(2 * n)]
    m = None
    for j in range(1, max_terms + 1):
        powers.append(powers[-1] @ F)
        norm = float(np.linalg.norm(powers[-1], 2))
        if m is None and norm < 0.5:
            m, theta = j, norm
        if m is not None and j % m == 0 and norm < 1e-12:
            break
    else:
        raise ValueError("No contracting block and tail found within max_terms")

    # The initial state and additive residual enter through the same map D.
    D = np.vstack((np.eye(n), np.eye(n)))
    inputs = (np.r_[b, np.zeros(n)][:, None], np.vstack((np.zeros((n, C.shape[0])), -L)), D)
    Hx = np.column_stack((np.eye(n), np.zeros((n, n))))
    Hv = np.column_stack((K, -K))
    block = np.array([[np.linalg.norm(Fs @ G, 2) for G in inputs] for Fs in powers[:m]])

    def response(H):
        seq = np.array([[np.linalg.norm(H @ Fj @ G, 2) for G in inputs] for Fj in powers[:-1]])
        scale = np.linalg.norm(H, 2) * norm
        tail = scale * block.sum(axis=0) / (1 - theta)
        initial = max(seq[:, 2].max(), scale * block[:, 2].max())
        margin = 1 + 1e-10
        return (seq.sum(axis=0) + tail) * margin, float(initial * margin), tail

    gx, ix, tx = response(Hx)
    gv, iv, tv = response(Hv)
    return Certificate(gx, gv, ix, iv, m, theta, j, tx, tv)


class FloorController:
    def __init__(self, A, b, C, K, L, alpha):
        if alpha <= 0:
            raise ValueError("The input floor must be positive")
        self.A, self.b, self.C, self.K, self.L = A, b, C, K, L
        self.alpha = alpha
        self.xhat = np.zeros(len(b))
        self.pending = None

    def command(self):
        if self.pending is not None:
            raise RuntimeError("Observe the previous command before requesting another")
        v = (self.K @ self.xhat).item()
        self.pending = max(v, self.alpha) if v >= 0 else min(v, -self.alpha)
        return self.pending

    def observe(self, y):
        if self.pending is None:
            raise RuntimeError("command() must precede observe(y)")
        u = self.pending
        self.xhat = (
            self.A @ self.xhat + self.b * u + self.L @ (np.asarray(y) / u - self.C @ self.xhat)
        )
        self.pending = None
