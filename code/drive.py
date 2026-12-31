"""Driven acoustic power ratio for a Lieb-Liniger guide. Numerical checks only.

Use hbar=m=g=1, Q=1+X on [-1/2,1], v=-J/n,
J=n(1)c(1), nu=omega/G=1/2. Extend Q smoothly and monotonically
to positive constants off a larger interval. Only X in [0,1] enters.
The real envelope is exp(-8 X^2/(1-X^2)) on |X|<1, zero outside.
Run python3 drive.py with NumPy and SciPy.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre

nu = 0.5
ks = 2 ** np.arange(6, 11)


def coefficients(order, degree):
    """Solve the two dressing equations and the opposite resolvent column."""
    t, b = roots_legendre(order)

    def kernel(x):
        return 1/(np.pi*(1+x*x))

    def gas(Q):
        y, h = Q*t, Q*b
        matrix = np.eye(order) - kernel(y[:, None]-y)*h
        source = np.column_stack((np.ones(order), y, kernel(y+Q)))
        values = np.linalg.solve(matrix, source)
        d, W, r = [1, Q, kernel(2*Q)] + (kernel(Q-y)*h) @ values
        c = W/d
        n = h @ values[:, 0]/(2*np.pi)
        return n, c, 1-4*c*r

    X = (1-np.cos(np.pi*np.arange(degree+1)/degree))/2
    n, c, alpha = np.array([gas(1+x) for x in X]).T
    v = -n[0]*c[0]/n

    def fit(values):
        return Chebyshev.fit(X, values, degree, domain=[0, 1])

    # Exact identities n'/n=1/c and c'=alpha. Divide polynomials before
    # evaluation to keep 1/w-1/(G X) regular all the way to X=0.
    x = Chebyshev([0.5, 0.5], domain=[0, 1])
    B = fit(alpha-v/c).integ(lbnd=0) // x          # w/X
    C = B // x                                     # (B-B(0))/X
    return B, C, fit(1/(v-c)), fit((1-alpha)/(2*c))


def run(order, degree, tol, panels):
    B, C, invz, ell = coefficients(order, degree)
    G = B(0)
    omega = nu*G
    g_eff = C(0)/G-ell(0)

    # Integrate R_+, R_- and the smooth multiplier of R_--R_+.
    def rhs(x, values):
        p, r, a = values
        b, h, l = B(x), invz(x), ell(x)
        return (1j*omega*p/(x*b)+l*r, 1j*omega*h*r+l*p,
                (l-1j*omega*(h-C(x)/(G*b)))*a)

    y0 = np.array([0, 1, 1], complex)
    slope = np.array([ell(0)/(1-1j*nu), 1j*omega*invz(0),
                      ell(0)-1j*omega*(invz(0)-C(0)/G**2)])
    start = 1e-8
    sol = solve_ivp(rhs, (start, 1), y0+start*slope, method="DOP853",
                    rtol=tol, atol=tol/10, dense_output=True)
    assert sol.success

    # Composite Gauss-Legendre on X=t^6 regularizes the endpoint.
    nodes, weights = roots_legendre(24)
    t = ((np.arange(panels)[:, None]+(1+nodes)/2)/panels).ravel()
    x = t**6
    dx = np.tile(weights, panels)*3*t**5/panels
    y = y0[:, None]+slope[:, None]*x
    y[:, x > start] = sol.sol(x[x > start])
    p, r, a = y
    chi = np.exp(-8*x*x/(1-x*x))
    base = dx*x**(-1j*nu)*a*(r-p)*chi
    dlog = -16*x/(1-x*x)**2

    def power(k):
        integral = np.sum(base*(dlog+1j*k)*np.exp(1j*k*x))
        return abs(integral)**2

    ratios = np.array([power(-k)/power(k) for k in ks])
    return G, g_eff, ratios


if __name__ == "__main__":
    coarse = run(40, 20, 1e-11, 256)
    G, g_eff, ratios = run(64, 28, 1e-13, 512)
    limit = np.exp(-2*np.pi*nu)
    error = np.log(ratios/limit)
    print("LL order, polynomial degree, tolerance, 24-point panels")
    print("coarse 40 20 1e-11 256")
    print("fine   64 28 1e-13 512")
    print("G %.11f  g_eff %.11f" % (G, g_eff))
    print("limit %.12f  4 nu g_eff %.11f" % (limit, 4*nu*g_eff))
    print("max absolute change in ratio %.3g" % max(abs(ratios-coarse[2])))
    print("   k    power ratio     k log(R/limit)   k^3 log(R(2k)^2/(R(k) limit))")
    for i, k in enumerate(ks):
        extra = "% .8f" % (k**3*(2*error[i+1]-error[i])) if i+1 < len(ks) else "-"
        print("%4d    %.12f    % .9f       %s" % (k, ratios[i], k*error[i], extra))
    assert max(abs(ratios-coarse[2])) < 1e-9
    assert np.all(ratios < limit)
    assert abs(ks[-1]*error[-1]-4*nu*g_eff) < 3e-5
