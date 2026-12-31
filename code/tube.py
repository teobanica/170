"""Scales and local dispersion in two one-dimensional 87Rb guides.

Run python3 tube.py from the code directory. Uses rubidium.py, NumPy
and SciPy. A count is the integrated stationary current over one drive
period, not a simultaneous population. The cutoff on energy is a local
diagnostic at the carrier. It sets no bound on a power measurement.
"""
from rubidium import h, hbar, mass, vg, calibration, make_solver, powers
from math import log, pi, sinh, sqrt
from scipy.optimize import brentq
from scipy.special import zeta
import numpy as np


kB = 1.380649e-23
a = 5.3e-9
f = 42000.
v0 = 4*pi*f*a
a_osc = sqrt(hbar/(2*pi*f*mass))
coef = -zeta(.5)/sqrt(2.)
factor = 1/(1-coef*a/a_osc)
nu, tolerance = .5, .1
ML, MR = 4.08, .5
carriers = (4, 8, 12, 16, 20, 24, 32, 48, 64, 128)


def flux(gas):
    return gas.n*gas.c


def tube_states(gas, j):
    def state(M):
        return gas(brentq(lambda Q: M*flux(gas(Q))-j, .1, 3., xtol=2e-15))

    return state(ML), state(1.), state(MR)


def response(gas, states):
    """Dimensionless scattering powers, conditioning, onset of gain."""
    left, sonic, right = states
    L, R = (log(g.d/sonic.d) for g in (left, right))
    p = powers(L, R)
    assert abs(p[0]+p[1]-p[2]-1) < 1.e-13

    def psi(g):
        return (1-g.alpha)/(2*(1+g.alpha))

    cond = sinh(2*R)/(4*(psi(right)-psi(sonic)))
    Qc = brentq(lambda Q: log(gas(Q).d/sonic.d)+R, left.Q, sonic.Q)
    return np.r_[p, cond, flux(sonic)/flux(gas(Qc))]


def scale(states, velocity, freq):
    """Columns Q, gamma, alpha, n, u, c, mc^2/(h f), mc^2/kB, Z(Q)."""
    length = hbar/(mass*velocity)
    j = flux(states[1])
    rows = []
    for g in states:
        assert abs(g.c/g.c_check-1) < 1e-8
        u = j*velocity/g.n
        c = g.c*velocity
        rows.append([g.Q, 1/g.n, g.alpha, 1.e-6*g.n/length, 1.e3*u,
                     1.e3*c, mass*c*c/(h*freq), 1.e9*mass*c*c/kB, g.d])
    return np.array(rows)


def energy_ratio(sonic, K, offset):
    """Use gas units, in which P=K*ell/W and E=E_rest-c_h*P."""
    if offset == 0:
        return 0.
    P, E = sonic.signed(offset)
    return K*E/(nu*sonic.c*abs(P))


def at_length(sonic, K, width):
    """width = W/ell. Invert signed momentum independently on both sides."""
    target = K/width
    assert target < 2*pi*sonic.n
    values = []
    for sign in (+1, -1):
        offset = brentq(lambda x: sign*sonic.signed(sign*x)[0]-target,
                        0., 2*sonic.Q, xtol=1.e-15)
        values.append(energy_ratio(sonic, K, sign*offset))
    return np.array(values)


def minimum(sonic, K, delta=tolerance):
    """Threshold widths in gas units and exact stationary throughput."""
    assert K > delta*nu
    widths = []
    for sign in (+1, -1):
        offset = brentq(lambda x: energy_ratio(sonic, K, sign*x)-delta,
                        0., 2*sonic.Q, xtol=1.e-15)
        P, E = sonic.signed(sign*offset)
        assert P*sign > 0 and E > 0
        widths.append(K/abs(P))
    wp, wm = widths
    scale = (1+sonic.alpha)*sonic.d/2
    count = 2*pi*sonic.n*wp/nu
    lower = scale*K*K/(nu*nu*delta)
    assert count > lower and scale > 1 and wp > wm
    np.testing.assert_allclose(at_length(sonic, K, wp)[0], delta, rtol=2.e-8)
    np.testing.assert_allclose(at_length(sonic, K, wm)[1], delta, rtol=2.e-8)
    return np.array([wp, wm, count, lower, count/lower])


def evaluate(states, velocity, freq, W):
    """SI calibration at fixed dimensionless sonic state."""
    sonic = states[1]
    ell = hbar/(mass*velocity)
    j = flux(sonic)
    J = j*velocity/ell
    c = sonic.c*velocity
    G = c/W
    period = 2*pi/(nu*G)
    D = (1+sonic.alpha)*sonic.d/2
    data = scale(states, velocity, freq)
    units = np.array([1.e3*velocity, 1.e6*ell, j, J, D])
    drive = np.array([G, 1.e12*hbar*G/(2*pi*kB), period,
                      sonic.n*W/ell, J*period, 1.e6*c*period])
    readings = np.array([at_length(sonic, K, W/ell) for K in carriers])
    mins = np.array([minimum(sonic, K) for K in carriers])
    mins[:, :2] *= ell
    np.testing.assert_allclose(mins[:, 2], J*2*pi*mins[:, 0]/(nu*c),
                               rtol=1.e-13)
    # First two columns in micrometers, third in seconds.
    cost = np.column_stack((mins[:, :2]*1.e6, mins[:, 2]/J, mins[:, 2:]))
    return dict(units=units, states=data, drive=drive, ratios=readings,
                thresholds=cost)


def run(wide_order, tube_order):
    gas = make_solver(tube_order)
    _, left, sonic, right = calibration(make_solver(wide_order))
    wide = (left, sonic, right)
    j = flux(gas(1.))
    tube = tube_states(gas, j)
    # The current unit v_g/ell_g changes quadratically with g.
    corrected = tube_states(gas, j/factor**2)
    result = {}
    for name, states, v, freq, W in [
            ("140 Hz leading", wide, vg, 140., 5.e-4),
            ("42 kHz leading", tube, v0, f, 1.e-4),
            ("42 kHz harmonic at fixed j", tube, v0*factor, f, 1.e-4),
            ("42 kHz harmonic at fixed J", corrected, v0*factor, f, 1.e-4)]:
        row = evaluate(states, v, freq, W)
        if states is not wide:
            row["scattering"] = response(gas, states)
        result[name] = row

    a0, a1, a2 = list(result.values())[1:]
    np.testing.assert_allclose(a0["thresholds"][:, 3:],
                               a1["thresholds"][:, 3:], rtol=1.e-13)
    np.testing.assert_allclose(a0["units"][3], a2["units"][3], rtol=1.e-13)
    return result


def display(results):
    print("a_osc %.8f nm   coefficient %.9f   g/g0 %.9f   (g/g0)^2 %.9f"
          % (1.e9*a_osc, coef, factor, factor**2))
    print("M_L %.2f M_R %.2f nu %.2f delta %.2f" % (ML, MR, nu, tolerance))
    print("Weak limit r2 %.9f d2 %.9f e2 %.9f"
          % tuple(powers(-log(ML)/6, -log(MR)/6)))
    for name, row in results.items():
        print("\n"+name)
        print("v_g mm/s %.9g   ell um %.9g   j %.9g   J /s %.9g   D %.9g"
              % tuple(row["units"]))
        print("   Q            gamma         alpha        n/um       u mm/s    c mm/s     mc^2/(hf)    mc^2/kB nK    Z")
        for label, obs in zip("LhR", row["states"]):
            print("%s  %-12.8g %-13.8g %-12.8g %-10.8g %-10.8g %-10.8g %-12.8g %-13.8g %.8g"
                  % (label, *obs))
        if "scattering" in row:
            print("r2 %.9f   d2 %.9f   e2 %.9f   condition %.8f   critical M_L %.8f"
                  % tuple(row["scattering"]))
        print("W = 500 um" if name.startswith("140") else "W = 100 um")
        print("G /s %.8g   hbar G/(2 pi kB) pK %.8g   T s %.8g   n_h W %.8g   J T %.8g   c_h T um %.8g"
              % tuple(row["drive"]))
        print("K       E+ ratio    E- ratio      W+ um       W- um        T+ s        JT+        lower       JT+/lower")
        for K, r, costs in zip(carriers, row["ratios"], row["thresholds"]):
            print("%3d %12.7g %11.7g %12.7g %11.7g %11.7g %12.7g %12.7g %12.9f"
                  % (K, *r, *costs))


if __name__ == "__main__":
    coarse, fine = run(1536, 48), run(2048, 96)
    display(fine)
    print("\nMaximum relative changes for orders 1536 to 2048 and 48 to 96")
    for key in list(fine.values())[1]:
        change = max(np.max(abs(coarse[name][key]/row[key]-1))
                     for name, row in fine.items() if key in row)
        print("%-15s %.4g" % (key, change))
        assert change < 1.e-7
