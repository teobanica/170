"""Stationary 87Rb example and signed dispersion at the imposed wave number.

Run python3 rubidium.py with NumPy and SciPy. These are floating point
comparisons within the zero temperature, strictly one-dimensional model.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from functools import lru_cache
from math import cosh, log, pi, sinh, tanh
import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.special import roots_legendre


h = 6.62607015e-34
hbar = h/(2*pi)
mass = 1.44316e-25
vg = 4*pi*140*5.3e-9       # g/hbar in m/s
ell = hbar/(mass*vg)       # length unit, m
unit_J = vg/ell            # current unit, atoms per second


def kernel(x):
    return 1/(pi*(1+x*x))


def make_solver(order):
    """Gauss-Legendre on [-Q,Q], even and odd solves on positive nodes."""
    if order % 2:
        raise ValueError("use an even quadrature order")
    nodes, weights = roots_legendre(order)
    nodes, weights = nodes[order//2:], weights[order//2:]

    @lru_cache(maxsize=256)
    class Gas:
        def __init__(self, Q):
            self.Q = Q
            t = self.t = Q*nodes
            w = np.sqrt(Q*weights)
            L = kernel(t[:, None]-t)*w[:, None]*w
            H = kernel(t[:, None]+t)*w[:, None]*w

            def dress(A, f, g):
                rhs = w[:, None]*np.column_stack((f, g))
                return solve(np.eye(len(t))-A, rhs, assume_a="pos",
                             check_finite=False)*w[:, None]

            # Weighted values of Z, W, and the sum and difference
            # of the two opposite endpoint resolvent columns.
            a, b = kernel(Q-t), kernel(Q+t)
            self.Z, sym = dress(L+H, np.ones_like(t), a+b).T
            self.W, asym = dress(L-H, t, a-b).T
            self.n = np.sum(self.Z)/pi
            self.d = 1+(a+b)@self.Z
            self.c = (Q+(a-b)@self.W)/self.d
            opposite = kernel(2*Q)+0.5*((a+b)@sym-(a-b)@asym)
            self.alpha = 1-4*self.c*opposite
            self.c_check = pi*self.n/self.d**2

        def signed(self, offset):
            """Signed P and energy minus c*P at rapidity Q+offset.

            Integrate the dressed columns using the arctangent primitive.
            atan2 evaluates the difference of the two arctangents directly.
            """
            def primitive(x):
                return np.arctan2(offset, 1+x*(x+offset))/pi

            a = primitive(self.Q-self.t)
            b = primitive(self.Q+self.t)
            correction = (a+b)@self.Z
            P = offset+correction
            E = offset*(self.Q-self.c+offset/2)+(a-b)@self.W-self.c*correction
            return P, E

    return Gas


def calibration(Gas):
    """Natural units. The right Mach number 1/2 is a modeling choice."""
    left = Gas(brentq(lambda Q: vg*Gas(Q).c-0.25e-3, 52., 53.))
    j = left.n*1.02e-3/vg

    def state(Q, M):
        g = Gas(Q)
        return M*g.n*g.c-j

    sonic = Gas(brentq(state, 84., 85., args=(1.,)))
    right = Gas(brentq(state, 106., 108., args=(0.5,)))
    return j, left, sonic, right


def powers(L, R):
    return np.array([tanh(R)**2, (cosh(L)/cosh(R))**2, (sinh(L)/cosh(R))**2])


def run(order):
    Gas = make_solver(order)
    j, left, sonic, right = calibration(Gas)
    ch = sonic.c*vg
    print("order", order)
    print("Q=1 gamma %.11g" % (1/Gas(1.).n))
    print("j %.11f   J %.11f/s" % (j, j*unit_J))
    rows = []
    print("    Q              n (/um)        u (mm/s)      c (mm/s)       gamma           alpha          Z")
    for s, gas in zip("LhR", (left, sonic, right)):
        row = np.array([gas.Q, gas.n*1e-6/ell, j*vg*1e3/gas.n, gas.c*vg*1e3,
                        1/gas.n, gas.alpha, gas.d])
        print("%s %14.9f %13.9f %13.9f %13.9f %15.10g %14.10f %13.9f" % (s, *row))
        rows.extend(row)
    discrepancy = max(abs(g.c/g.c_check-1) for g in (left, sonic, right))
    print("maximum relative discrepancy in sound identity %.4g" % discrepancy)
    assert discrepancy < 1e-8

    L, R = (log(g.d/sonic.d) for g in (left, right))
    p = powers(L, R)
    weak = powers(-log(4.08)/6, -log(0.5)/6)
    print("Lambda_L %.11f   Lambda_R %.11f" % (L, R))
    print("                 |r|^2          |d|^2          |e|^2")
    print("model        %.11f  %.11f  %.11f" % tuple(p))
    print("weak limit   %.11f  %.11f  %.11f" % tuple(weak))
    assert abs(p[0]+p[1]-p[2]-1) < 1.e-13

    def slope(a):
        return (1-a)/(2*(1+a))

    rj = slope(right.alpha)-slope(sonic.alpha)
    log_deriv = 4*rj/sinh(2*R)
    trans_deriv = -2*tanh(R)*rj
    print("d log |r|^2 / d log j %.11g   reciprocal %.8f" % (log_deriv, 1/log_deriv))
    print("d log T / d log j %.11g" % trans_deriv)

    def gain_equation(Q):
        return log(Gas(Q).d/sonic.d)+R

    cutoff = Gas(brentq(gain_equation, 55., sonic.Q))
    Mcrit = j/(cutoff.n*cutoff.c)
    weak_Mcrit = 2*(1+(2**(1/3)+2**(-1/3)-2)*j**(-1/3)/pi)
    print("M_L for unit fast power %.10f   first correction %.10f" % (Mcrit, weak_Mcrit))

    # W = c_h/G, K = k_phys*W, nu = omega/G. Compare local energy to
    # hbar*omega. The entries are scales, not experimental lower bounds.
    K, nu = 64., 0.5
    Wb = hbar*K**1.5/(mass*ch*np.sqrt(8*nu))
    W2 = hbar*(1+sonic.alpha)*K*K/(4*nu*mass*sonic.d*ch)
    times = lambda w: 2*pi*w/(nu*ch)
    print("K %.1f  nu %.1f" % (K, nu))
    print("           W (mm)     period (s)")
    for name, W in (("Bog.cubic", Wb), ("LL.quad", W2)):
        print("%-9s %.9f  %.9f" % (name, W*1e3, times(W)))

    def ratio(offset):
        P, E = sonic.signed(offset)
        return K*E/(nu*sonic.c*abs(P))

    crossings = []
    for sign in (+1, -1):
        offset = sign*brentq(lambda y: ratio(sign*y)-1, 0.01, 2.)
        P, E = sonic.signed(offset)
        assert P*sign > 0 and E > 0
        W = K*ell/abs(P)
        assert abs(E*unit_J*W/(nu*ch)-1) < 1.e-10
        crossings.append(W)
        print("LL %+d     %.9f  %.9f  P %.9f  offset %.9f" %
              (sign, W*1e3, times(W), P, offset))

    # Independent inversion at fixed momentum by solving for the rapidity.
    def at_length(W, sign):
        target = K*ell/W
        offset = sign*brentq(lambda y: sign*sonic.signed(sign*y)[0]-target,
                             0., 4.)
        return ratio(offset)

    ratios = []
    print(" W (mm)      period (s)     E(+)/(hbar omega)   E(-)/(hbar omega)")
    for W in (Wb, W2, 1.e-3, 2.e-3, 5.e-3):
        pair = [at_length(W, sign) for sign in (+1, -1)]
        print("%10.7f  %13.8f     %.10f          %.10f" %
              (W*1e3, times(W), *pair))
        ratios.extend(pair)
    for sign, W in zip((+1, -1), crossings):
        assert abs(at_length(W, sign)-1) < 1.e-9

    W = 0.0005
    print("Fixed W %.3f mm, period %.6f s" % (W*1e3,times(W)))
    print(" K  E(+)/(hbar omega)   E(-)/(hbar omega)")
    for K in (8, 12, 16, 20, 24, 32, 48, 64):
        pair = [at_length(W, sign) for sign in (+1, -1)]
        print("%2d     %.10f          %.10f" % (K,*pair))
        ratios.extend(pair)

    return {"states": np.r_[rows, j], "powers": p, "inverse": [log_deriv, trans_deriv, Mcrit],
            "lengths": [Wb, W2, *crossings], "ratios": ratios}


if __name__ == "__main__":
    print("g/hbar %.11g m/s   length unit %.10f um  S/h %.10g Hz" %
          (vg, ell*1.e6, unit_J/(2*pi)))
    low, high = run(1536), run(2048)
    for key in high:
        ratio = np.array(low[key])/np.array(high[key])
        print("maximum relative change, %-10s %.5g" % (key, np.max(abs(ratio-1))))
        np.testing.assert_allclose(low[key], high[key], rtol=2.e-6, atol=0.)
