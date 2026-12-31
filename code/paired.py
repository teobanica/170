"""Three outgoing powers for both signs of a harmonic drive. Numerical test only.

Use hbar=m=g=1, Q=1+X on [-1/2,1/2], J=n(1)c(1), nu=omega/G=1/2,
and no incident sound at X=1/2. Evaluate both left-moving modes at X=-1/2.
The real envelope is exp(-8 X^2/(1/4-X^2)) on |X|<1/2, zero outside.
Run python3 paired.py with NumPy and SciPy.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre

nu = 0.5
radius = 0.5
ks = np.array([32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024])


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

    X = -radius*np.cos(np.pi*np.arange(degree+1)/degree)
    X[degree//2] = 0
    n, c, alpha = np.array([gas(1+x) for x in X]).T
    nh, ch = n[degree//2], c[degree//2]
    v = -nh*ch/n

    def fit(values):
        return Chebyshev.fit(X, values, degree, domain=[-radius, radius])

    # Exact identities n'/n=1/c and c'=alpha. Divide polynomials before
    # evaluation to keep 1/w-1/(G X) regular all the way to X=0.
    x = Chebyshev([0., radius], domain=[-radius, radius])
    B = fit(alpha-v/c).integ(lbnd=0) // x          # w/X
    C = B // x                                     # (B-B(0))/X
    return B, C, fit(1/(v-c)), fit((1-alpha)/(2*c)), np.sqrt(nh/ch), fit(np.sqrt(n/c))


def run(order, degree, tol, panels):
    B, C, invz, ell, qh, q = coefficients(order, degree)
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
    # Composite Gauss-Legendre on |X|=radius*t^6 for the horizon integrals.
    nodes, weights = roots_legendre(24)
    t = ((np.arange(panels)[:, None]+(1+nodes)/2)/panels).ravel()
    xabs = radius*t**6
    dx = np.tile(weights, panels)*3*radius*t**5/panels
    chi = np.exp(-8*xabs**2/(radius**2-xabs**2))
    start = 1e-8

    def side(sign):
        """Use initial data at the crossing to form both output basis vectors."""
        x = sign*xabs
        sol = solve_ivp(rhs, (sign*start, sign*radius), y0+sign*start*slope,
                        method="DOP853", rtol=tol, atol=tol/10, dense_output=True)
        assert sol.success
        y = y0[:, None]+slope[:, None]*x
        y[:, xabs > start] = sol.sol(x[xabs > start])
        p, r, a = y
        # a = (q/q_h) exp(-i omega b), with b smooth on the whole interval.
        fast = -sign*qh/2*dx*chi*xabs**(-1j*nu)*a*(r-p)
        slow = qh/2*dx*chi*abs(a)*np.conj(r-p)
        dlog = -16*radius**2*x/(radius**2-x*x)**2

        def integrals(k):
            # B integral from 0 to sign*radius, delta contribution ordered
            # from left to right on either half.
            f = (dlog+1j*k)*np.exp(1j*k*x)
            return np.sum(fast*f), np.sum(slow*f)

        p, r, a = sol.y[:, -1]
        singular = radius**(1j*nu)*np.conj(a)/abs(a)*np.conj([r, p])
        return np.array([p, r]), singular, integrals

    right, sr, int_r = side(+1)
    left, sl, int_l = side(-1)
    assert abs(abs(right[1])**2-abs(right[0])**2-1) < 100*tol
    assert abs(abs(left[1])**2-abs(left[0])**2-1) < 100*tol

    def response(k):
        br, dr = int_r(k)
        bl, dl = int_l(k)
        hr = -sr[1]*br/right[1]             # no right incident wave
        hl = hr+dr+dl
        out, inc = sr*br+right*hr
        negative, positive = sl*bl+left*hl
        assert abs(inc) < 1e-12
        power = abs(out)**2
        balance = (power+abs(positive)**2-abs(negative)**2)/power
        signed = abs(br)**2-abs(bl)**2+abs(hl)**2-abs(hr)**2
        assert abs(balance-signed/power) < 5000*tol
        return power, balance

    def shooting(k):
        """Check the variation of constants by integrating the forced ODE."""
        def rhs_forced(x, values):
            p, r = values
            t = radius**2-x*x
            if t > 0:
                chi = np.exp(-8*x*x/t)
                drive = q(x)/2*chi*np.exp(1j*k*x)*(1j*k-16*radius**2*x/t**2)
            else:
                drive = 0.
            return (1j*omega*p/(x*B(x))+ell(x)*r-drive,
                    1j*omega*invz(x)*r+ell(x)*p-drive)

        # Particular solution with U_-(0) = 0, to which we add a common
        # multiple of the regular solution to meet the right boundary data.
        slope_forced = -qh/2*1j*k*np.array([1/(1-1j*nu), 1])
        values = []
        for sign in (+1,-1):
            sol = solve_ivp(rhs_forced, (sign*start, sign*radius),
                            sign*start*slope_forced, method="DOP853",
                            rtol=2e-12, atol=2e-13)
            assert sol.success
            values.append(sol.y[:, -1])
        h = -values[0][1]/right[1]
        power = abs(values[0][0]+h*right[0])**2
        negative, positive = values[1]+h*left
        return power, (power+abs(positive)**2-abs(negative)**2)/power

    check = max(abs(np.array(shooting(k))-response(k)).max() for k in (64,-64))
    assert check < 1e-8
    plus, minus = [np.array([response(sign*k) for k in ks]).T for sign in (+1,-1)]
    single = minus[0]/plus[0]
    paired = -plus[1]/minus[1]
    return G, g_eff, single, paired, plus[1], minus[1], check


if __name__ == "__main__":
    coarse = run(40, 24, 1e-11, 256)
    G, g_eff, single, paired, zp, zm, check = run(64, 36, 1e-13, 512)
    limit = np.exp(-2*np.pi*nu)
    print("LL order, interpolation degree, integration tolerance, 24-point panels")
    print("coarse 40 24 1e-11 256")
    print("fine   64 36 1e-13 512")
    print("G %.11f  D %.11f" % (G, g_eff))
    print("limit %.15f  4 nu D %.11f" % (limit, 4*nu*g_eff))
    err = max(abs(single-coarse[2]).max(), abs(paired-coarse[3]).max())
    print("max absolute change in either ratio %.3g" % err)
    print("max absolute difference from direct forced shooting at k=64 %.3g" % check)
    print("   k    one channel        Z+             Z-              -Z+/Z-          deviation")
    for row in zip(ks, single, zp, zm, paired, paired-limit):
        print("%4d    %.12f   %.10f  % .10f    %.15f  % .4g" % row)
    assert err < 1e-9
    assert np.all(zp > 0) and np.all(zm < 0)
    assert np.max(abs(paired[-4:]-limit)) < 1e-11
    assert abs(ks[-1]*np.log(single[-1]/limit)-4*nu*g_eff) < 1e-3
