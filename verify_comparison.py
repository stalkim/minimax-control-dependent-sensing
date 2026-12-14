"""Enclose the nominal comparison in the paper with integer endpoints.

The calculation treats stored binary64 inputs as exact rationals. NumPy
holds matrices of integer intervals. The bounds apply to real-arithmetic
feedback on the archived linear plant.
"""

import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

P = 180
S = 10**P


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def ceil_div(x, y):
    return -((-x) // y)


class Interval:
    """Closed interval [lo, hi] / S. Constructor arguments are scaled."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        if type(lo) is not int or type(hi) is not int or lo > hi:
            raise ValueError((lo, hi))
        self.lo, self.hi = lo, hi

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        b = interval(other)
        return Interval(self.lo + b.lo, self.hi + b.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-interval(other))

    def __rsub__(self, other):
        return interval(other) + (-self)

    def __abs__(self):
        return Interval(max(self.lo, -self.hi, 0), max(-self.lo, self.hi))

    def __mul__(self, other):
        b = interval(other)
        t = [self.lo * b.lo, self.lo * b.hi, self.hi * b.lo, self.hi * b.hi]
        return Interval(min(t) // S, ceil_div(max(t), S))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = interval(other)
        check(b.hi < 0 or b.lo > 0, "denominator contains zero")
        return self * Interval(S * S // b.hi, ceil_div(S * S, b.lo))

    def sq(self):
        a = abs(self)
        return a * a

    def sqrt(self):
        check(self.lo >= 0, "negative radicand")
        a, b = math.isqrt(S * self.lo), math.isqrt(S * self.hi)
        return Interval(a, b + int(b * b < S * self.hi))

    def print_bounds(self):
        # Exact outward rounding to ten places, for reporting only.
        scale = 10 ** (P - 10)

        def fmt(i):
            return ("-" if i < 0 else "") + f"{abs(i) // 10**10}.{abs(i) % 10**10:010d}"

        return [fmt(self.lo // scale), fmt(ceil_div(self.hi, scale))]


def interval(x):
    if isinstance(x, Interval):
        return x
    # Fraction(float) uses the precise integer ratio of a stored binary64.
    q = Fraction(x)
    a, b = int(q.numerator) * S, int(q.denominator)
    return Interval(a // b, ceil_div(a, b))


def largest(items):
    items = list(items)
    return Interval(max(a.lo for a in items), max(a.hi for a in items))


def matrix(rows):
    return np.array([[interval(v) for v in row] for row in rows], dtype=object)


def zeros(n, m):
    return np.full((n, m), interval(0), dtype=object)


def eye(n):
    x = zeros(n, n)
    np.fill_diagonal(x, interval(1))
    return x


def inverse(x):
    # Nonzero pivots certify invertibility of each of the two Gram matrices.
    n = x.shape[0]
    aug = np.hstack((x, eye(n)))
    for i in range(n):
        pivot = aug[i, i]
        aug[i, :] = aug[i, :] / pivot
        for j in range(n):
            if j != i:
                aug[j, :] = aug[j, :] - aug[i, :] * aug[j, i]
    return aug[:, n:]


def determinant(x):
    total = interval(0)
    for p in itertools.permutations(range(len(x))):
        inv = sum(a > b for a, b in itertools.combinations(p, 2))
        total += (-1) ** inv * math.prod(x[i, j] for i, j in enumerate(p))
    return total


def frob(x):
    return sum(t.sq() for t in x.flat).sqrt()


def norm(x):
    if min(x.shape) == 1:
        return frob(x)
    # Exact spectral norm formula for a matrix with two columns.
    check(x.shape[1] == 2, "wrong column count")
    g = x.T @ x
    a, b, c = g[0, 0], g[0, 1], g[1, 1]
    return ((a + c + ((a - c).sq() + 4 * b.sq()).sqrt()) / 2).sqrt()


def pair_sum(M):
    check(M.shape[1] % 2 == 0, "unpaired output")
    return sum(norm(M[:, j : j + 2]) for j in range(0, M.shape[1], 2))


def powers(A, count):
    out = [eye(len(A))]
    for _ in range(count):
        out.append(out[-1] @ A)
    return out


def cyclic(A, b, C, X, root, d):
    Ap = powers(A, 36)
    G = np.hstack([Ap[i] @ b for i in reversed(range(32))])
    observability = np.vstack([C @ Ap[i] for i in range(4)])
    Gright = G.T @ inverse(G @ G.T)
    observability_pinv = inverse(observability.T @ observability) @ observability.T
    h = sum(Ap[i] @ b for i in range(4))
    Ss = -Gright @ Ap[36]
    Sa = -Gright @ Ap[32] @ h
    Se = Ss @ observability_pinv
    end = -Ap[36] @ observability_pinv
    prev = Ss @ end
    first, recurrent = [d * root], [d * root]
    for j in range(32):
        row = slice(j, j + 1)
        shared = abs(Sa[j, 0]) * d * root + root / d * pair_sum(Se[row])
        first.append(shared + X * norm(Ss[row]))
        recurrent.append(shared + root / d * pair_sum(prev[row]))
    P0, z, T = eye(4), zeros(4, 1), zeros(4, 8)
    q, ell = [], []
    p = matrix([[0, -1, 0, -1, 0, 1, 0, 1, 0, 1, 0, 1, 0, -1, 0, -1]]).T
    for i in range(36):
        M = np.hstack((P0 @ end, T))
        q.append(norm(z))
        ell.append(pair_sum(M))
        if i == 9:
            pair = norm(z * d + (M @ p) / d)
        if i < 4:
            P0, z = A @ P0, A @ z + b
        else:
            row = slice(i - 4, i - 3)
            P0 = A @ P0 + b @ Ss[row]
            z = A @ z + b @ Sa[row]
            T = A @ T + b @ Se[row]
    Q, L = largest(q), largest(ell)
    return dict(
        Q=Q,
        L=L,
        ideal_d0=(L / Q).sqrt(),
        c_pair=pair,
        first=largest(first),
        recurrent=largest(recurrent),
    )


def observer(A, b, C, K, L, X, root, d):
    Z, Id = zeros(4, 4), eye(4)
    F = np.block([[A + b @ K, -b @ K], [Z, A - L @ C]])
    Hx, Hv = np.hstack((Id, Z)), np.hstack((K, -K))
    J = np.vstack((Id, Id))
    Gn, Ge = np.vstack((b, zeros(4, 1))), np.vstack((zeros(4, 2), -L))
    m, T = 48, 288
    base = powers(F, m)
    blocks = powers(base[m], T // m)
    Ft = [B @ R for B in blocks[:-1] for R in base[:-1]]
    theta = frob(base[m])
    check(theta.hi < S, "failed to enclose a contracting power")

    def gain(H, G, sup=False):
        vals = [norm(H @ f @ G) for f in Ft]
        prefix = largest(vals) if sup else sum(vals)
        tail = frob(H) * frob(blocks[-1]) * sum(frob(r @ G) for r in base[:-1]) / (1 - theta)
        # The sum of the tail bounds also bounds the tail supremum.
        return Interval(prefix.lo, prefix.hi + tail.hi)

    ax, bx = gain(Hx, Gn), gain(Hx, Ge)
    av, bv, mv = gain(Hv, Gn), gain(Hv, Ge), gain(Hv, J, sup=True)
    return dict(
        theta=theta,
        ax=ax,
        bx=bx,
        av=av,
        bv=bv,
        Mv=mv,
        ideal_df=(bx / ax).sqrt(),
        Kx=ax * d + bx / d,
        observer_input=largest([root * d, X * mv + root * (av * d + bv / d)]),
    )


def verify(path):
    raw = path.read_bytes()
    model = json.loads(raw)
    check(model["H"] == 32 and model["dt"] == 0.05, "incorrect design")
    A, C, K, L = [matrix(model[k]) for k in ("A", "Cbar", "K_f", "L_f")]
    b = matrix([model["b"]]).T
    X = Interval(interval("0.034").lo, interval(0.034).hi)
    eps = interval("3.494e-9")
    d0 = Interval(interval("116.92").lo, interval("116.93").hi)
    df = Interval(interval("4.807").lo, interval("4.809").hi)
    ref = json.loads((path.parent / "bounds.json").read_bytes())
    for key, window in [("d0", d0), ("observer_multiplier", df)]:
        stored = interval(ref[key])
        check(window.lo < stored.lo <= stored.hi < window.hi, key + " outside interval")
    cap = interval(ref["epsilon_common"])
    check(0 < cap.lo <= cap.hi < eps.lo, "stored common cap outside interval")
    r = dict(X=X, d0=d0, df=df)
    for s in ("1.21", "1.22"):
        r["det_" + s] = determinant(eye(4) * interval(s) - A)
    check((r["det_1.21"] * r["det_1.22"]).hi < 0, "no sign change")
    r.update(cyclic(A, b, C, X, eps.sqrt(), d0))
    r["cyclic_upper"] = r["Q"] * d0 + r["L"] / d0
    # The cyclic cap halves sqrt(epsilon) after imposing the radius bound X.
    check((X.sq() / (16 * r["Q"] * r["L"])).hi < eps.lo, "analytical cap")
    r.update(observer(A, b, C, K, L, X, eps.sqrt(), df))
    for k in ("d0", "df"):
        v, window = r["ideal_" + k], r[k]
        check(window.lo < v.lo <= v.hi < window.hi, "ideal " + k + " outside window")
    for k, limit in [
        ("first", "0.56"),
        ("recurrent", "0.56"),
        ("observer_input", "0.69"),
        ("Kx", "15"),
        ("cyclic_upper", "288"),
    ]:
        check(r[k].hi < interval(limit).lo, "upper bound on " + k)
    check(r["c_pair"].lo > interval(273).hi, "periodic lower bound")
    return {
        "selected_model_sha256": hashlib.sha256(raw).hexdigest(),
        "epsilon_ceiling_exact": "3.494e-9",
        "decimal_places_internal": P,
        "intervals": {k: v.print_bounds() for k, v in r.items()},
        "strict_lower_bound_on_nominal_ratio": "273/15",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            verify(Path(__file__).parent / "reference_tables/selected_model.json"),
            indent=2,
            sort_keys=True,
        )
    )
