"""Regular acoustic scattering on both sides of a smooth sonic crossing.

Run python3 scattering.py with NumPy and SciPy (>=1.12). Units hbar=m=g=1.
The profile has Q(0)=1 and constant ends Q(-1)=0.4, Q(1)=1.6.
Test both log-power trace identities and regenerate Figure 3.
All integrations and checks use floating point arithmetic.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import solve_ivp, simpson, cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre

amp = 0.6


def gauss(n):
    t, b = roots_legendre(n)
    return (t+1)/2, b/2


def bump(x):
    return np.exp(-x*x/np.maximum(1-x*x, 1.e-100))


def primitive(x, order):
    """Integral of bump from 0 to x for 0 <= x <= 1."""
    y, h = gauss(order)
    return x*(bump(np.asarray(x)[..., None]*y) @ h)


def dressing(order):
    """Return n,c,alpha,q at the rapidity endpoint Q."""
    t, b = roots_legendre(order)

    def kernel(x):
        return 1/(np.pi*(1+x*x))

    def gas(Q):
        y, h = Q*t, Q*b
        matrix = np.eye(order)-kernel(y[:, None]-y)*h
        source = np.column_stack((np.ones(order), y, kernel(y+Q)))
        values = np.linalg.solve(matrix, source)
        d, W, r = [1, Q, kernel(2*Q)] + (kernel(Q-y)*h) @ values
        c = W/d
        n = h @ values[:, 0]/(2*np.pi)
        return n, c, 1-4*c*r, np.sqrt(n/c)

    return gas


def coefficients(gas, J, degree):
    """Interpolate smooth data in delta=Q-1. Avoid cancellation near w=0."""
    delta = amp*np.cos(np.pi*np.arange(degree+1)/degree)
    n, c, alpha, _ = np.array([gas(1+d) for d in delta]).T
    v = -J/n

    def fit(values):
        return Chebyshev.fit(delta, values, degree, domain=[-amp, amp])

    # dlog(n)/dQ=1/c and dc/dQ=alpha. Integrate dw/dQ from the crossing.
    D = Chebyshev([0, amp], domain=[-amp, amp])
    return fit(alpha-v/c).integ(lbnd=0)//D, fit(1/(v-c)), fit((1-alpha)/(2*c))


def second_spatial(order):
    """pi I_3 on each arm by direct dressing and differentiation at Gauss nodes."""
    gas = dressing(order)
    n0, c0, _, _ = gas(1.)
    J = n0*c0
    slope = amp/primitive(1., 2*order)
    x, weights = gauss(2*order)
    shift = slope*primitive(x, 2*order)
    q1 = slope*bump(x)

    # p'(X) = 1/R(Q), lambda = A(Q) Q'(X). All functions entering A
    # are analytic near each positive quadrature point. Differentiate
    # the discretized dressing system by a complex step in Q.
    def factors(Q):
        n, c, alpha, _ = gas(Q)
        R = (c*c-(J/n)**2)/(2*c)
        return R, R*(1-alpha)/(2*c)

    def integral(sign):
        Q = 1+sign*shift
        R, A = np.array([factors(u) for u in Q]).T
        step = 1.e-20
        Aq = np.array([factors(u+1j*step)[1].imag/step for u in Q])
        q2 = -2*sign*x*q1/(1-x*x)**2
        lam = A*q1
        dlam = R*(Aq*q1*q1+A*q2)
        return np.pi * (weights @ ((dlam**2+lam**4)/abs(R)))

    return np.array([integral(1), integral(-1)])


def run(nu, order, degree, panels, tol, start):
    gas = dressing(order)
    n0, c0, alpha0, q0 = gas(1.)
    J = n0*c0
    slope = amp/primitive(1., 2*order)
    G = (1+alpha0)*slope
    l0 = slope*(1-alpha0)/(2*c0)
    W, invz, ell = coefficients(gas, J, degree)
    u = np.linspace(-start, 0, panels+1)
    x = np.exp(u)
    delta = slope*primitive(x, 2*order)
    dQ = slope*bump(x)
    a, weights = gauss(2*order)
    da = slope*primitive(a, 2*order)

    def side(sign):
        # Independent spatial integral via direct dressing at Gauss nodes.
        n, c, alpha, _ = np.array([gas(1+sign*d) for d in da]).T
        v = -J/n
        l = slope*bump(a)*(1-alpha)/(2*c)
        rhs = np.pi * (weights @ (l*l/abs(1/(v+c)-1/(v-c))))
        Lam = np.log(gas(1+sign*amp)[3]/q0)

        # u=log|X|, P=G p, P-u -> 0 at the horizon. L = X l.
        X, D = sign*x, sign*delta
        Pdot = G*X*(1/(D*W(D))-invz(D))
        L = X*dQ*ell(D)
        assert np.min(Pdot) > 0
        data = CubicSpline(u, np.stack((Pdot, L), axis=1))
        # Pdot-1 = O(exp(u)), so the lower tail is Pdot(u_min)-1+O(exp(2u_min)).
        Pend = data.integrate(-start, 0)[0]-start+(Pdot[0]-1)

        # C = exp(-i omega s_-) U obeys this system. Restore A_+ at the end.
        def block(freq):
            def ode(t, values):
                p, r = values.reshape(2, -1)
                h, k = data(t)
                return np.concatenate(((1j*h)*freq*p+k*r, k*p))

            initial = np.concatenate((l0*X[0]/(1-1j*freq), np.ones_like(freq)))
            sol = solve_ivp(ode, (-start, 0), initial, method="DOP853",
                            rtol=tol, atol=tol/100, t_eval=[0.])
            assert sol.success
            p, m = sol.y[:, -1].reshape(2, -1)
            return p*np.exp(-1j*freq*Pend), m

        # Solve by bands; a high frequency forces small time steps.
        cuts = np.searchsorted(nu, [15, 63, 255], side="right")
        all_bands = [block(a) for a in np.split(nu, cuts) if a.size]
        plus, minus = map(np.concatenate, zip(*all_bands))
        return plus, minus, rhs, Lam

    return J, G, side(1), side(-1)


def amplitudes(R, L):
    return np.array([R[0]/R[1], L[1]/R[1], L[0]/R[1]])  # r,d,e


def spectrum(nu, G, R, L):
    # y=log2(1+nu). Use log(1+|T12|^2) to avoid cancellation for H_R or H_L near 1.
    p = np.array([R[0], L[0]])
    return G*np.log(2)*(1+nu)*np.log1p(abs(p)**2)


def main():
    N = 64
    nu = np.exp2(np.arange(11*N+1)/N)-1
    # Compare amplitude and dressing resolutions on the common interval.
    coarse = run(nu[:6*N+1:2], 32, 24, 8192, 1.e-10, 14.)
    J, G, R, L = run(nu, 64, 40, 16384, 1.e-12, 17.)
    amp = amplitudes(R, L)
    r, d, e = abs(amp)**2
    print("LL order, interpolation degree, log-space panels, rtol, -log|X_start|")
    print("coarse  32  24   8192  1e-10  14   through nu=63")
    print("fine    64  40  16384  1e-12  17   through nu=2047")
    print("J %.12f   G %.12f" % (J, G))
    print("                   R                 L")
    ref = np.array([R[2], L[2]])
    print("Lambda    % .12f   % .12f" % (R[3], L[3]))
    print("space     % .12f   % .12f" % tuple(ref))
    space_change = abs(ref-np.array([coarse[2][2], coarse[3][2]]))
    print("change         %.2e          %.2e" % tuple(space_change))
    delta = abs(amp[:, :6*N+1:2]-amplitudes(*coarse[2:])).max()
    print("max complex amplitude change through nu=63  %.3g" % delta)
    print("max absolute signed flux defect             %.3g" % max(abs(r+d-e-1)))
    assert delta < 1.e-8 and max(space_change) < 1.e-10
    assert max(abs(r+d-e-1)) < 1.e-10
    for name, (p, m, _, Lam) in zip(("R", "L"), (R, L)):
        err = max(abs(p[0]-np.sinh(Lam)), abs(m[0]-np.cosh(Lam)))
        defect = max(abs(abs(m)**2-1-abs(p)**2))
        print("%s   zero frequency defect %.3g   transfer defect %.3g" % (name, err, defect))
        assert err < 1.e-9 and defect < 1.e-10
    print("   nu       |r|^2            |d|^2            |e|^2")
    for j in [0,1,2,3,4,5,6]:
        i = j*N
        print("%5.0f   % .10e  % .10e  % .10e" % (nu[i],r[i],d[i],e[i]))

    values = spectrum(nu, G, R, L)
    print("Integrals of log H_R and log H_L. Simpson rule in y=log2(1+nu), dy=1/64")
    print("  nu_max    int log H_R     int log H_L        fraction_R    fraction_L")
    for j in range(1,11):
        i = j*N
        trace = simpson(values[:,:i+1], dx=1/N)
        print("%6.0f   %.11f   %.11f   %.8f    %.8f" % (nu[i], *trace, *(trace/ref)))
    print("dy       int log H_R-ref_R  int log H_L-ref_L    through nu=1023")
    for stride in [4,2,1]:
        diff = simpson(values[:,:10*N+1:stride], dx=stride/N)-ref
        print("1/%d       % .5e       % .5e" % (N//stride, *diff))
    assert max(abs(diff)) < 1.e-8
    cumulative = cumulative_simpson(values, dx=1/N, initial=0)/ref[:, None]
    plot(nu, N, r, d, e, cumulative)

    # The omega^2 weighting makes the second moment sensitive to the tail.
    ref3 = second_spatial(64)
    print("Second trace                   R                 L")
    print("pi I3                 % .12f   % .12f" % tuple(ref3))
    change3 = abs(ref3-second_spatial(32))
    print("change from order 32       %.2e           %.2e" % tuple(change3))
    assert max(change3/ref3) < 1.e-9
    moments = values*(G*nu)**2
    print("  nu_max    int omega^2 log H_R    int omega^2 log H_L     fraction_R   fraction_L")
    for j in range(1,12):
        i = j*N
        trace = simpson(moments[:,:i+1], dx=1/N)
        print("%6.0f    % .12e     % .12e   %.10f   %.10f" % (nu[i], *trace, *(trace/ref3)))
    print("dy       diff_R            diff_L         through nu=2047")
    for stride in [4,2,1]:
        diff3 = simpson(moments[:,::stride], dx=stride/N)-ref3
        print("1/%d       % .5e       % .5e" % (N//stride, *diff3))
    print("relative errors         %.3e         %.3e" % tuple(abs(diff3)/ref3))
    assert max(abs(diff3)/ref3) < 1.e-7


def plot(nu, N, r, d, e, cumulative):
    """Emit a TikZ fragment; use the article's sea, berry and gold colors."""
    from pathlib import Path
    lines = []
    put = lines.append
    put(r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize,line join=round,line cap=round]")
    sea = r"sea,line width=1.15pt"
    berry = r"berry,line width=1.1pt,dash pattern=on 3.5pt off 1.65pt"
    gold = r"gold,line width=1.15pt"

    def axes(shift, xticks, yticks):
        put(r"\begin{scope}[xshift=%scm]" % shift)
        put(r"\draw[black!25] (0,0) rectangle (6.2,4);")
        for x, tick in xticks:
            put(r"\draw[black!13] (%.4f,0)--(%.4f,4) node[below,pos=0,black] {$%s$};"
                % (x,x,tick))
        for y, tick in yticks:
            put(r"\draw[black!13] (0,%.4f)--(6.2,%.4f) node[left,pos=0,black] {$%s\%%$};"
                % (y,y,tick))
        put(r"\node at (3.1,-.74) {$\nu=\omega/G$};")

    def curve(style, x, y, label, pos):
        put(r"\draw[%s] (%.2f,4.40)--(%.2f,4.40) node[right] {$%s$};"
            % (style,pos,pos+.48,label))
        put(r"\draw[%s] plot coordinates {" % style)
        for a,b in zip(x,y):
            put("(%.5f,%.5f)" % (a,b))
        put("};")

    axes(0, [(i*6.2/6, "%g" % (i/2)) for i in range(7)],
         [(i*4/6.5, i) for i in (0,2,4,6)])
    s = slice(0, 2*N+1)
    x = nu[s]*6.2/3
    curve(sea, x, r[s]*400/6.5, r"|r|^2", .34)
    curve(gold, x, (d[s]-1)*400/6.5, r"|d|^2-1", 2.19)
    curve(berry, x, e[s]*400/6.5, r"|e|^2", 4.65)
    put(r"\end{scope}")
    axes(7.85, [(i*6.2/7, 2**i-1) for i in range(8)],
         [(i*4/105, i) for i in (0,25,50,75,100)])
    s = slice(0, 7*N+1, 2)
    x = np.arange(7*N+1)[s]*6.2/(7*N)
    curve(sea, x, cumulative[0,s]*400/105, r"H_R", 1.60)
    curve(berry, x, cumulative[1,s]*400/105, r"H_L", 3.55)
    put(r"\end{scope}")
    put(r"\end{tikzpicture}")
    Path(__file__).with_name("scattering-plot.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
