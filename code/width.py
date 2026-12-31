"""Transverse sound laws and the reflected power at zero frequency.

Run python3 width.py alongside rubidium.py. Uses NumPy and SciPy.
Frequencies in Hz, speeds in m/s and densities in atoms/m, except where
indicated. All comparisons are at zero temperature. The radial calculation
uses a local stationary transverse GP ground state at each line density.
"""
from functools import lru_cache
from math import log, sqrt
from rubidium import h, mass, vg, ell, make_solver, powers
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_laguerre, eval_laguerre

a = 5.3e-9
frequency = 140.
scale = h*frequency/mass
u_i, c_i = 1.02e-3, 0.25e-3
u_o, c_o = 0.24e-3, 0.57e-3
M_left = u_i/c_i


def trial_law(dmu):
    """Parameter y = n a. Chemical potential measured in transverse quanta."""
    @lru_cache(maxsize=256)
    def state(y):
        return y/a, sqrt(scale*y*dmu(y))
    return state


def radial(order):
    """Derivative of the radial GP chemical potential in the Laguerre basis.

    The basis is exp(-r^2/2) L_i(r^2)/sqrt(pi). Use t=2r^2 in the
    quartic matrix elements, giving the weight exp(-t) and polynomial
    degree at most 4(order-1). The nodes below integrate these exactly
    in exact arithmetic. The same symmetric bordered matrix is used for
    the Newton steps and for differentiation in y.
    """
    t, w = roots_laguerre(2*order)
    i = np.arange(order)
    L = eval_laguerre(i[:, None], 0.5*t)
    energy = 1.+2*i

    def dmu(y):
        # Continue from the ground state at y=0.
        v = np.eye(order)[0]
        mu = 1.
        for density in np.linspace(0., y, 1+int(np.ceil(y/0.125)))[1:]:
            for _ in range(20):
                f = v@L
                nonlinear = 2*L@(w*f**3)
                A = np.diag(energy-mu)+6*density*(L*(w*f*f))@L.T
                rhs = np.r_[(energy-mu)*v+density*nonlinear, (1.-v@v)/2]
                jac = np.block([[A, -v[:, None]], [-v[None, :], np.zeros((1, 1))]])
                if np.max(abs(rhs)) < 5e-14:
                    break
                step = np.linalg.solve(jac, rhs)
                v -= step[:-1]
                mu -= step[-1]
            else:
                raise RuntimeError("unconverged transverse state")
        assert v[0] > 0.9 and 1. < mu < 1.+2*y
        return np.linalg.solve(jac, np.r_[-nonlinear, 0.])[-1]
    return trial_law(dmu)


def lieb(order):
    """Parameter Q in natural gas units. Return a state in physical units."""
    gas = make_solver(order)
    @lru_cache(maxsize=256)
    def state(Q):
        g = gas(Q)
        return g.n/ell, g.c*vg
    return state


def experiment(law, lo, hi):
    """Separate calibrations, common Mach numbers and common current tests."""
    def solve(func):
        return law(brentq(lambda p: func(*law(p)), lo, hi, xtol=2e-14))

    ji = u_i*solve(lambda n, c: c-c_i)[0]
    jo = u_o*solve(lambda n, c: c-c_o)[0]
    print("J inside %.5f, J outside %.5f, ratio %.6f" % (ji, jo, jo/ji))
    result = [ji, jo]
    for J, M in [(ji, .5), (ji, u_o/c_o), (9412.017, .5)]:
        def at(mach):
            return solve(lambda n, c: mach*n*c-J)
        nl, cl = at(M_left)
        nh, ch = at(1.)
        nr, cr = at(M)
        left = .5*log((nl/cl)/(nh/ch))
        right = .5*log((nr/cr)/(nh/ch))
        reflected, fast, slow = powers(left, right)
        assert abs(reflected+fast-slow-1) < 1e-12
        nc, cc = solve(lambda n, c: .5*log((n/c)/(nh/ch))+right)
        critical = J/(nc*cc)
        test = M*(cr/ch)**3
        assert abs(log(test)+3*(right+log(M)/6)) < 1.e-10
        print("  J=%11.4f M_R=%.6f  c_h=%.8f mm/s  4na_h=%.6f  4na_R=%.6f" %
              (J, M, ch*1000, 4*nh*a, 4*nr*a))
        print("    reflected %.9f  fast %.9f  slow %.9f  M_c %.7f  C %.8f" %
              (reflected, fast, slow, critical, test))
        result.extend([nh, ch, nr, cr, reflected, fast, slow, critical, test])
    return np.array(result)


if __name__ == "__main__":
    for name, slope in [("Frozen GP", lambda y: 2.),
                        ("Gerbier", lambda y: 2./sqrt(1.+4*y))]:
        print(name)
        experiment(trial_law(slope), 0.01, 0.5)
    for name, create, orders, lo, hi in [
        ("Radial GP", radial, (18, 30), .01, .5),
        ("Lieb-Liniger", lieb, (1536, 2048), 40., 125.)]:
        values = []
        for order in orders:
            print(name, "order", order)
            values.append(experiment(create(order), lo, hi))
        difference = np.max(abs(values[0]/values[1]-1.))
        print("Maximum relative change %.3g" % difference)
        assert difference < 2.e-7
