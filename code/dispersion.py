"""Numerical Fourier integrals for the two-component signed dispersion model.

Use hbar=m=g=G=Q_h=1 and nu=1/2. Solve the dressing equations and
compute the signed dispersion, including its nonpolynomial terms, on
|p|<=1.4. No extension of the symbol is sampled in the tests.
Requires Python 3, NumPy and SciPy. Run python3 dispersion.py.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.special import roots_legendre
from scipy.optimize import brentq

nu = 0.5
T = 2.
bound = 1.4


def gas(order, degree):
    """Delta(p)=E(p)/p where the signed rest energy has c_h p subtracted."""
    t, b = roots_legendre(order)

    def kernel(v):
        return 1/(np.pi*(1+v**2))

    matrix = np.eye(order)-kernel(t[:, None]-t)*b
    source = np.column_stack((np.ones(order), t, kernel(t+1)))
    data = np.linalg.solve(matrix, source)*b[:, None]
    d, w, res = [1., 1., kernel(2.)]+kernel(1.-t) @ data
    alpha = 1-4*(w/d)*res
    beta = (1+alpha)/(4*d)
    p = bound*np.cos(np.pi*np.arange(degree+1)/degree)
    # Newton inversion of P(s)=int_1^s Z(v)dv. Integrate the kernel exactly.
    s = 1+p/d
    for _ in range(8):
        v = s[:, None]-t
        z = 1+kernel(v) @ data[:, 0]
        mom = s-1+(np.arctan(v)-np.arctan(1-t)) @ data[:, 0]/np.pi
        s -= (mom-p)/z
    assert max(abs(mom-p)) < 1.e-13
    v = s[:, None]-t
    z, w = (kernel(v) @ data[:, :2]).T
    dz, dw = ((-2*v*kernel(v)/(1+v**2)) @ data[:, :2]).T
    z, w, dw = z+1, w+s, dw+1
    # E''(p)=d(W/Z)/dp. Starting with the curvature avoids cancellation.
    ddE = Chebyshev.fit(p, (dw*z-w*dz)/z**3, degree, domain=[-bound,bound])
    energy = ddE.integ(2, lbnd=0.)
    delta = energy // Chebyshev([0,bound], domain=energy.domain)
    delta -= delta(0.)
    assert abs(delta.deriv()(0.)-beta) < 1.e-11
    return delta, beta, delta.deriv(2)(0.)/2


def envelope(x, slope):
    a = 1+slope*x+x**3
    f = np.exp(-8*x*x/(1-x*x))
    return f*a, f*(slope+3*x*x-a*16*x/(1-x*x)**2)


def Fourier(k, slope, cutoff, points, order):
    """Integrate over y=xi-sigma*k, resolving each possible zero of xi."""
    u, weights = roots_legendre(order)
    u, weights = (1+u)/2, weights/2
    nodes, dy = [], []
    for left in range(-cutoff, cutoff, 4):
        # The low-k tests place both singularities at panel endpoints.
        if left in (-k,k):
            nodes.append(left+4*u**5)
            dy.append(20*u**4*weights)
        elif left+4 in (-k,k):
            nodes.append(left+4-4*u**5)
            dy.append(20*u**4*weights)
        else:
            nodes.append(left+4*u)
            dy.append(4*weights)
    y, dy = np.concatenate(nodes), np.concatenate(dy)
    x = np.arange(1,points//2)*2/points
    # Periodic trapezoidal rule in X, using even and odd parts separately.
    base = np.exp(-8*x*x/(1-x*x))
    yx = np.outer(y,x)
    hat = (1+2*(np.cos(yx) @ base)-2j*(np.sin(yx) @ (base*(slope*x+x**3))))*2/points
    return y, dy*hat/(2*np.pi)


def integrals(k, rho, slope, model, phase_index=None):
    """Return right/left column integrals for positive and negative drives.

    Remove the common Gamma factor, k^(i nu), and a constant unit phase.
    At phase zeros use the exact central angle and integrate its increment.
    """
    delta, cutoff, points, order = model
    y, weight = Fourier(k, slope, cutoff, points, order)
    u, h = roots_legendre(order)
    u, h = (u+1)/2, h/2
    if phase_index is None:
        center = k*((delta(rho*u)-delta(-rho*u)) @ h)/2
        cc, sc = np.cos(center), np.sin(center)
    else:
        cc, sc = 0., (-1.)**phase_index
    values = []
    for sign in (1,-1):
        p = rho*(sign+np.outer(y/k, u))
        assert np.max(abs(p)) < bound
        pos, neg = delta(p) @ h, delta(-p) @ h
        odd = y*(pos+neg)/2
        even = y*(pos-neg)/2
        rot = np.array([cc*np.cos(even)-sc*np.sin(even),
                        -sc*np.cos(even)-cc*np.sin(even)])
        xi = sign*k+y
        phase = np.exp(1j*(nu*np.log(abs(xi)/k)-odd))
        tilt = np.exp(np.sign(xi)*np.pi*nu/2)
        # Compute both Mellin integrals, retaining the opposite Fourier tail.
        values.append([rot @ (phase*weight*tilt), rot @ (phase*weight/tilt)])
    return np.array(values)


def both_ends(A, first=False):
    powers = abs(A)**2
    powers = powers[:,:,0] if first else powers.sum(axis=2)
    return max(abs(powers[:,1]/powers[:,0]*np.exp(2*np.pi*nu*np.array([1,-1]))-1))


def run(params):
    n, degree, cutoff, points, order = params
    delta, a, b = gas(n, degree)
    model = delta, cutoff, points, order
    slope = 0.8
    print("order degree cutoff points panel-order", *params)
    print("a* %.12f  b* %.12f" % (a,b))
    print("rho   k   k[log(Q-/Q+)+2 pi nu]   limit    difference")
    coeff = []
    for rho in (0.15,0.3,0.6):
        f, df = envelope(-delta(np.array([rho,-rho])), slope)
        exact = -4*nu*(df @ f)/(f @ f)
        for k in (512,2048,8192):
            A = integrals(k, rho, slope, model)
            plus, minus = np.sum(abs(A[:,0])**2, axis=1)
            value = k*(np.log(minus/plus)+2*np.pi*nu)
            coeff.append(value)
            print("%.2f %5d   % .10f   % .10f    % .3e" % (rho,k,value,exact,value-exact))
        assert abs(value-exact)<1.e-5

    # slope=0, chi'''(0)=6 and chi''(0)=-16.
    D = -a*a/16-b
    extra = (.25+(nu-T*D)**2)/(.25+(nu+T*D)**2)
    print("T %.1f  first-entry limit after division by exp(-2 pi nu) %.12f" % (T,extra))
    u, h = roots_legendre(order)
    u, h = (u+1)/2, h/2
    factors = []
    print(" n       k          rho        normalized ratio     difference   end defect")
    for j in (1,3,7,15,31):
        def angle(rho):
            return T*((delta(rho*u)-delta(-rho*u)) @ h)/(2*rho**2)
        target = np.pi*(j+.5)
        rho = brentq(lambda p: angle(p)-target, 1.e-5, .15, xtol=1.e-16)
        assert abs(angle(rho)-target)<1.e-9
        k = T/rho**2
        A = integrals(k, rho, 0., model, j)
        value = abs(A[1,0,0]/A[0,0,0])**2*np.exp(2*np.pi*nu)
        factors.append(value)
        print("%2d  %11.3f   %.8f   %.11f     % .3e   %.2e"
              % (j,k,rho,value,value-extra,both_ends(A,True)))
    assert abs(value-extra)<1.e-4
    defects = []
    print("k    maximum relative discrepancy between ends, total powers, rho=0.05")
    for k in (16,32,64,128):
        defect = both_ends(integrals(k,.05,slope,model))
        print("%3d  %.4e" % (k,defect))
        defects.append(defect)
    assert defects[-1]<1.e-8
    return np.array(coeff),np.array(factors),np.array(defects)


if __name__ == "__main__":
    coarse = run((40,32,240,512,12))
    fine = run((64,48,320,768,20))
    changes = [max(abs(c-f)) for c,f in zip(coarse,fine)]
    print("max absolute change in coefficients %.4g, phase-zero factors %.4g, end defects %.4g"
          % tuple(changes))
    assert max(changes)<1.e-6
