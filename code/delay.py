"""Recover the gradient from the right reflected power in scattering.py."""
from scattering import run
import numpy as np
from scipy.integrate import simpson

def recover(intervals, cutoff, order, degree, panels, tol, start):
    nu = np.linspace(0, cutoff, intervals+1)
    J, G, R, L = run(nu, order, degree, panels, tol, start)
    r = R[0]/R[1]
    measured = abs(r)**2
    excess = measured/(1-measured)
    # Frequencies and delays are given here in ordinary dimensionless units.
    omega = G*nu
    delays = np.arange(2, 13, dtype=float)
    K = simpson(excess*np.cos(delays[:,None]*omega), x=omega, axis=1)/np.pi
    assert np.min(K) > 0
    return G, delays[:-1], K[:-1], np.log(K[:-1]/K[1:])

if __name__ == "__main__":
    coarse = recover(1024, 24., 32, 24, 8192, 1.e-10, 14.)
    G, s, K, estimate = recover(3072, 32., 64, 40, 16384, 1.e-12, 17.)
    print("LL order, interpolation degree, panels, rtol, -log|X_start|, nu_max, steps")
    print("coarse  32  24   8192  1e-10  14  24  1024")
    print("fine    64  40  16384  1e-12  17  32  3072")
    print("G %.12f" % G)
    print(" s           K(s)         log(K(s)/K(s+1))      error     change")
    for row in zip(s, K, estimate, estimate-G, estimate-coarse[3]):
        print("%2d        %.10e   %.11f    % .3e    % .3e" % row)
    assert abs(estimate[5]-G) < 1.e-3
