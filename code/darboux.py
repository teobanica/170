"""Numerical Darboux comparison on the right arm, including the phase.

Run python3 darboux.py with NumPy and SciPy. Add --plot to write the
TikZ fragment darboux-plot.tex using the colors of the paper.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar


def f(p):
    return -0.4*np.exp(-p*p/(1-p*p)) if abs(p) < 1 else 0.


def profile(rho, tol):
    # Second component is the integral from 1 down to p.
    def rhs(p, z):
        t = z[0]
        return f(p)*(1-t*t)+rho*t, f(p)

    sol = solve_ivp(rhs, (1., -1.), [0., 0.], dense_output=True,
                    method="DOP853", rtol=tol, atol=tol/100, max_step=.02)
    assert sol.success
    tm, end = sol.y[:, -1]

    def values(p):
        if p <= -1:
            return tm*np.exp(rho*(p+1)), end
        return sol.sol(p) if p < 1 else (0., 0.)

    def logq(p):
        t, integral = values(p)
        return 2*np.arctanh(t)+end-integral

    def lam(p):
        t, _ = values(p)
        return f(p)+2*rho*t/(1-t*t)

    return logq, lam


def transfer(lam, x0, omega, tol):
    # Propagate the second column directly, without using the predicted phase.
    def rhs(p, z):
        b, a = z.reshape(2, -1)
        h = lam(p)*np.exp(-1j*omega*p)
        return np.concatenate([h*a, h.conj()*b])

    z = np.concatenate([np.zeros_like(omega), np.ones_like(omega)]).astype(complex)
    for lo, hi, step in [(x0, -1., .12), (-1., 1., .02)]:
        if hi > lo:
            sol = solve_ivp(rhs, (lo, hi), z, method="DOP853", rtol=tol,
                            atol=tol/100, max_step=step)
            assert sol.success
            z = sol.y[:, -1]
    b, a = z.reshape(2, -1)
    return a, b


def compare(tol, depth):
    omega = np.arange(81)/20
    a, b = transfer(f, -1., omega, tol)
    curves = []
    print("relative tolerance %.2g, tail depth %g" % (tol, depth))
    for rho in (.4, 1.2):
        logq, lam = profile(rho, tol)
        u, v = transfer(lam, -1-depth/rho, omega, tol)
        phase = (1j*omega+rho)/(1j*omega-rho)
        da = max(abs(u-a))
        db = max(abs(v-phase*b))
        assert max(da, db) < 1e-8
        peak = minimize_scalar(lambda p: -logq(p), bounds=(-1., 1.), method="bounded")
        print("G %.1f  max log(q/q_h) %.10f  location %.7f  end %.10f" %
              (rho, -peak.fun, peak.x, logq(1)))
        print("       max error in a %.3g  max error in b %.3g" % (da, db))
        curves.append((logq, abs(u)**2))
    print("max difference in H_R %.3g" % max(abs(curves[0][1]-curves[1][1])))
    return omega, curves


def plot(omega, curves):
    out = []
    put = out.append
    put(r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize,line join=round,line cap=round]")
    for j in (0, 1):
        put(r"\begin{scope}[xshift=%gcm]" % (j*7.9))
        x0, x1, dx = (-6,2,2) if j==0 else (0,4,1)
        y0, y1, dy = (0,.8,.2) if j==0 else (1,1.28,.05)
        x = lambda t: 6.2*(t-x0)/(x1-x0)
        y = lambda t: 3.75*(t-y0)/(y1-y0)
        put(r"\draw[black!25] (0,0) rectangle (6.2,3.75);")
        for t in range(x0,x1+1,dx):
            put(r"\draw[black!13] (%.4f,0)--(%.4f,3.75) node[below,pos=0,black] {$%g$};" % (x(t),x(t),t))
        for t in np.arange(y0,y1+.0001,dy):
            put(r"\draw[black!13] (0,%.4f)--(6.2,%.4f) node[left,pos=0,black] {$%g$};" % (y(t),y(t),t))
        if j==0:
            put(r"\node at (3.1,-.67) {$p$};")
            put(r"\node at (3.1,4.14) {$\log(q/q_h)$};")
            for i, (color,g) in enumerate([("sea",.4),("berry",1.2)]):
                yy = 3.32-i*.47
                put(r"\draw[%s,line width=1.15pt] (.32,%g)--(.85,%g) node[right,black] {$G=%g$};"%(color,yy,yy,g))
            h = y(curves[0][0](1))
            put(r"\draw[gold,densely dashed] (0,%.5f)--(6.2,%.5f);"%(h,h))
            put(r"\node[gold,anchor=south west] at (.23,%.5f) {$\Lambda_R$};" % h)
            for i,color in enumerate(("sea","berry")):
                put(r"\draw[%s,line width=1.15pt] plot coordinates {" % color)
                for p in np.linspace(-6,2,201):
                    put("(%.5f,%.5f)"%(x(p),y(curves[i][0](p))))
                put("};")
        else:
            put(r"\node at (3.1,-.67) {$\omega$};")
            put(r"\node at (3.1,4.14) {$H_R(\omega)$};")
            put(r"\draw[sea,line width=1.15pt] plot coordinates {")
            for t,h in zip(omega,curves[0][1]):
                put("(%.5f,%.5f)"%(x(t),y(h)))
            put("};")
            for t,h in zip(omega[::5],curves[1][1][::5]):
                put(r"\draw[berry,line width=.9pt,fill=white] (%.5f,%.5f) circle (1.7pt);"%(x(t),y(h)))
            put(r"\draw[sea,line width=1.15pt] (3.63,3.32)--(4.16,3.32) node[right,black] {$G=0.4$};")
            put(r"\draw[berry,line width=.9pt,fill=white] (3.895,2.85) circle (1.7pt);")
            put(r"\node[anchor=west] at (4.16,2.85) {$G=1.2$};")
        put(r"\end{scope}")
    put(r"\end{tikzpicture}")
    with open("darboux-plot.tex", "w", encoding="ascii") as handle:
        handle.write("\n".join(out)+"\n")


if __name__ == "__main__":
    coarse = compare(1e-10, 28.)
    omega, curves = compare(1e-12, 38.)
    print("max change in H_R %.3g" %
          max(max(abs(x[1]-y[1])) for x,y in zip(coarse[1],curves)))
    print("  omega   H_R(G=0.4)     H_R(G=1.2)")
    for i in range(0, len(omega), 10):
        print("%7.2f   %.10f   %.10f" % (omega[i],curves[0][1][i],curves[1][1][i]))
    if "--plot" in sys.argv:
        plot(omega, curves)
