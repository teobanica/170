"""Reflected power at finite frequency for the same exterior Mach profile.

Run python3 contrast.py with width.py, rubidium.py and scattering.py.
The independent variable x is position in units c_h/G. All laws have
the same log Mach profile, which does not imply the same applied potential.
"""
from width import trial_law, radial, lieb, u_i, c_i, u_o, c_o
from scattering import bump, gauss, primitive
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

nu = np.array([0., .125, .25, .5, 1.])
H = np.log(2.)


def speeds(law, lo, hi, degree, tube=False):
    """Fit log(c/c_h) as a function of h=log(n*c/J) on [0, log 2]."""
    def solve(func):
        return brentq(lambda p: func(*law(p)), lo, hi, xtol=2e-14)
    if tube:
        n, c = law(1.)
        current = n*c
    else:
        current = u_i*law(solve(lambda n, c: c-c_i))[0]
    # Sample the original state parameter, using both endpoints.
    ph, pr = (solve(lambda n, c: n*c-current*r) for r in (1., 2.))
    grid = ph+(pr-ph)*.5*(1.-np.cos(np.arange(degree+1)*np.pi/degree))
    n, c = np.array([law(p) for p in grid]).T
    logm = np.log(n*c/current)
    assert max(abs(logm[0]), abs(logm[-1]-H)) < 1.e-9
    logc = Chebyshev.fit(logm, np.log(c/c[0]), degree, domain=[0., H])
    logc = logc-logc(0.)
    check = np.tanh(.5*np.log(n[-1]*c[0]/(n[0]*c[-1])))**2
    return logc, check


def reflection(logc, order, start, tol):
    """Riccati integration of U_+/U_- on the subsonic arm."""
    slope = logc.deriv()
    d = H/primitive(1., order)
    nodes, weights = gauss(order)

    def rhs(x, ratio):
        t = x/d
        h = x*(weights@bump(t*nodes))
        # w=c(1-exp(-h)) and z=-c(1+exp(-h)), here in units of c_h.
        phase = 2*np.exp(-logc(h))/(-np.expm1(-2*h))
        ell = (.5-slope(h))*bump(t)
        return 1j*nu*phase*ratio+ell*(1.-ratio**2)

    initial = start*(.5-slope(0.))/(1.-1j*nu)
    sol = solve_ivp(rhs, (start, d), initial, method="DOP853",
                    atol=tol/100., rtol=tol)
    assert sol.success
    return abs(sol.y[:, -1])**2



def moments(logc, order, start, tol):
    """Travel variance integral and exact second-order transfer coefficient.

    Coordinate u=log(x). C=exp(i nu tau) A_+, D=A_-, tau=G p. Expand
    C,D in (i nu)^j to order two. A constant shift of tau drops out of
    V and of |C|. The first three integrated moments use d log q.
    """
    slope = logc.deriv()
    d = H/primitive(1., order)
    nodes, weights = gauss(order)

    def rhs(u, state):
        tau, _, _, _, c0, d0, c1, d1, c2, d2 = state
        x = np.exp(u)
        t = x/d
        h = x*(weights@bump(t*nodes))
        phase = 2*x*np.exp(-logc(h))/(-np.expm1(-2*h))
        ell = x*(.5-slope(h))*bump(t)
        return [phase, ell, ell*tau, ell*tau**2,
                ell*d0, ell*c0, phase*c0+ell*d1, ell*c1,
                phase*c1+ell*d2, ell*c2]

    v = np.log(start)
    a = start*(.5-slope(0.))
    initial = [v, a, a*(v-1.), a*(v*v-2*v+2), a, 1., a, 0., a, 0.]
    sol = solve_ivp(rhs, (v, np.log(d)), initial, method="DOP853",
                    atol=tol/100., rtol=tol)
    assert sol.success
    _, L, m1, m2, c0, d0, c1, d1, c2, d2 = sol.y[:, -1]
    V = m2-m1*m1/L
    curvature = 2*c0*c2-c1*c1
    assert abs(c0-np.sinh(L)) < 1.e-9
    assert abs(curvature-(2*d0*d2-d1*d1)) < 1.e-9
    return L, V, curvature


def run(nll, nrad, ntube, degree, order, start, tol):
    print("LL order %d, radial basis %d, tube LL order %d" % (nll, nrad, ntube))
    print("degree %d, quadrature %d, start %.1g, relative tolerance %.1g" %
          (degree, order, start, tol))
    print("d %.10f" % (H/primitive(1., order)))
    print("law         "+"".join("%15.3f" % f for f in nu))
    rows = []
    extra = []
    error = 0.
    for name, law, lo, hi in [
        ("LL", lieb(nll), 40., 125.),
        ("frozen GP", trial_law(lambda y: 2.), .01, .5),
        ("Gerbier", trial_law(lambda y: 2./np.sqrt(1.+4*y)), .01, .5),
        ("radial GP", radial(nrad), .01, .5),
        ("tube LL", lieb(ntube), .5, 2.)]:
        fit, zero = speeds(law, lo, hi, degree, tube=(name == "tube LL"))
        row = reflection(fit, order, start, tol)
        rows.append(row)
        extra.append((name, *moments(fit, order, start, tol)))
        error = max(error, abs(row[0]-zero))
        print("%-12s" % name+"".join("%15.10f" % p for p in row))
    print("Maximum absolute error at zero frequency %.4g" % error)
    assert error < 1.e-8
    print("law                   Lambda               V           -H''/2")
    for name, L, V, curvature in extra:
        print("%-12s %15.10f %15.10f %15.10f" % (name, L, V, curvature))
    print("thresholds on nu for comparison by V, curvature and Jensen")
    for i, j in [(3, 1), (2, 1), (1, 0), (1, 4), (0, 4)]:
        name, L, V, curvature = extra[i]
        ref, B = extra[j][:2]
        t1 = np.sqrt(2*(np.sinh(L)-np.sinh(B))/(np.cosh(L)*V))
        t2 = np.sqrt((np.sinh(L)**2-np.sinh(B)**2)/curvature)
        tj = np.sinh(L)*np.arccos(np.sinh(B)/np.sinh(L))/np.sqrt(curvature)
        print("%-10s vs %-10s %11.8f %11.8f %11.8f" % (name, ref, t1, t2, tj))
    return np.array(rows), np.array([s[1:] for s in extra])


if __name__ == "__main__":
    # Independent end-speed consistency check. The rounding test changes
    # every speed in its least favorable direction by 0.005 mm/s.
    eps = 5.e-6
    B = u_o*c_o**2/(u_i*c_i**2)
    Bmin = (u_o-eps)*(c_o-eps)**2/((u_i+eps)*(c_i+eps)**2)
    print("B = %.9f, minimum after rounding = %.9f" % (B, Bmin))
    coarse = run(1536, 18, 40, 12, 72, 1.e-7, 2.e-10)
    fine = run(2048, 30, 64, 18, 128, 1.e-9, 2.e-12)
    diff = np.max(abs(fine[0]-coarse[0]))
    print("Maximum absolute change in reflected power %.4g" % diff)
    assert diff < 1.e-8
    changes = np.max(abs(fine[1]-coarse[1]), axis=0)
    print("Maximum absolute changes in Lambda, V, curvature", *("%.4g"%s for s in changes))
    assert changes.max() < 1.e-7
