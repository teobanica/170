"""One nominal 87Rb guide. Direct shooting of incident and forced acoustic waves.

Run python3 guide.py in the same folder as rubidium.py and scattering.py.
Natural gas units are used for dressing. In the wave equations distance is
measured in W=c_h/G, speed in c_h and angular frequency in G.
"""
from rubidium import make_solver, calibration, vg
from scattering import bump, primitive
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre

frequencies = np.array([0., .125, .25, .5, 1., 2., 4.])
carriers = np.array([8., 12., 16., 20., 24., 32., 48., 64., 96., 128.])
nu0 = .5


def background_profile(gas,left,sonic,right,j,degree):
    """Dimensionless background used by both scattering and work tests."""
    ch = sonic.c
    A = (right.Q-left.Q)/2
    B = (right.Q+left.Q)/2-sonic.Q
    V = ch/(1+sonic.alpha)
    end = A/(V*primitive(1., 128))
    assert A > 2*abs(B) and end > 1
    # Interpolate smooth gas data once. Integrate the derivative of w so
    # that the numerical sonic point and zero of w agree exactly.
    dom = np.array([left.Q-sonic.Q, right.Q-sonic.Q])
    t = B+A*np.cos(np.arange(degree+1)*np.pi/degree)
    n,c,alpha,q = np.array([(g.n,g.c,g.alpha,g.d/sonic.d)
                              for g in (gas(sonic.Q+r) for r in t)]).T

    def fit(values):
        return Chebyshev.fit(t, values, degree, domain=dom)

    dq = Chebyshev([B,A], domain=dom)
    speed = fit((alpha+j/(n*c))/ch).integ(lbnd=0)//dq
    iz = fit(-ch/(j/n+c))
    ell = fit((1-alpha)/(2*c))
    impedance = fit(q)
    assert abs(speed(0)*V-1) < 2e-8
    # Signed integral of bump from 0 to x/end by Gauss quadrature.
    nodes, weights = roots_legendre(96)
    nodes = (nodes+1)/2
    weights = weights/(2*primitive(1., 128))

    def background(x):
        r = x/end
        u = r*(weights @ bump(r*nodes))
        du = V/A*bump(r)
        s = u*(A+B*u)
        return s*speed(s), iz(s), ell(s)*(A+2*B*u)*du, impedance(s)

    return background, A,B,V,end,ch,ell,iz


def experiment(order, degree, tol, start):
    gas = make_solver(order)
    j, left, sonic, right = calibration(gas)
    background,A,B,V,end,ch,ell,iz = background_profile(gas,left,sonic,right,j,degree)
    # The first block has a unit incident coefficient at the sonic point
    # and no drive. Other columns use vanishing data there and the drives.
    m = len(frequencies)
    K = np.r_[carriers, -carriers]
    omega = np.r_[frequencies, np.full(len(K),nu0)]
    seed = np.zeros((2, len(omega)), complex)
    seed[1,:m] = 1
    slope = np.array([V*ell(0)*seed[1], 1j*omega*iz(0)*seed[1]])
    slope[:,m:] = -.5j*K
    slope[0] /= 1-1j*omega

    def rhs(x, z):
        w, invz, l, q = background(x)
        p, u = z.reshape(2,-1)
        res = np.array([1j*omega*p/w+l*u, 1j*omega*invz*u+l*p])
        if abs(x) < 1:
            y = 1-x*x
            res[:,m:] -= q/2*np.exp(-8*x*x/y+1j*K*x)*(1j*K-16*x/y**2)
        return res.ravel()

    def shoot(sign):
        x0 = sign*start
        out = solve_ivp(rhs, (x0, sign*end), (seed+x0*slope).ravel(),
                        method="DOP853", rtol=tol, atol=tol/100)
        assert out.success
        return out.y[:,-1].reshape(2,-1)

    R, L = shoot(1), shoot(-1)
    r, d, e = abs(np.array([R[0,:m], L[1,:m], L[0,:m]])/R[1,:m])**2
    assert np.max(abs(r+d-e-1)) < 1e-8
    a, b = np.log(right.d/sonic.d), np.log(left.d/sonic.d)
    pred = np.array([np.tanh(a),np.cosh(b)/np.cosh(a),np.sinh(b)/np.cosh(a)])**2
    error0 = np.max(abs(np.array([r[0], d[0], e[0]])-pred))
    assert error0 < 5e-8
    # Add a common homogeneous wave to set U_- on the right to zero.
    i = np.where(frequencies == nu0)[0][0]
    corr = -R[1,m:]/R[1,i]
    out = R[0,m:]+corr*R[0,i]
    negative, positive = L[:,m:]+corr*L[:,i,None]
    power = abs(out)**2
    signed = 1+(abs(positive)**2-abs(negative)**2)/power
    p, n = np.split(power,2)
    zp, zn = np.split(signed,2)
    ratio, balance = n/p, -zp/zn
    assert np.all(zp > 0) and np.all(zn < 0)
    total = 1+(abs(positive)**2+abs(negative)**2)/power
    ap, an = np.split(total/abs(signed),2)
    return A,B,V,end,ch*vg,error0,np.array([r,d,e]),np.array([ratio,balance]),np.array([ap,an])


def calibration_test(ratios, sensitivity):
    # Fixed independent fractional errors in the 3 power calibrations.
    b = ratios[1]
    ap, an = sensitivity
    t = np.exp(-2*np.pi*nu0)
    # Exact range at 0.3 percent channel error.
    delta = 0.003
    assert (delta*sensitivity).max()<1
    low = b*(1-delta*ap)/(1+delta*an)
    high = b*(1+delta*ap)/(1-delta*an)
    # Largest channel tolerance for a 1 percent relative target.
    l, h = .99*t, 1.01*t
    tol = np.minimum((b-l)/(b*ap+l*an), (h-b)/(b*ap+h*an))
    return np.array([ap,an,low,high,tol])



if __name__ == "__main__":
    coarse = experiment(1536,18,1e-10,1e-8)
    A,B,V,end,ch,err0,powers,ratios,sens = experiment(2048,26,2e-12,1e-10)
    pchange = np.max(abs(coarse[-3]-powers))
    rchange = np.max(abs(coarse[-2]-ratios))
    print("LL order, degree, relative tolerance, start in units of W")
    print("coarse 1536 18 1e-10 1e-8")
    print("fine   2048 26 2e-12 1e-10")
    print("A %.9f B %.9f V %.9f end/W %.9f c_h %.10f mm/s" % (A,B,V,end,1e3*ch))
    print("zero frequency test %.4g, max changes powers %.4g, ratios %.4g"%(err0,pchange,rchange))
    print(" nu      reflected      fast           slow")
    for row in zip(frequencies,*powers):
        print("%5.3f    %.10f   %.10f   %.10f" % row)
    print("   K    upstream        signed          signed-exp(-pi)")
    for row in zip(carriers,*ratios,ratios[1]-np.exp(-np.pi)):
        print("%4d    %.10f    %.12f    % .4g" % row)
    assert max(pchange,rchange) < 5e-8
    assert abs(ratios[1,-1]-np.exp(-np.pi)) < 1e-7

    test = calibration_test(ratios,sens)
    delta = np.max(abs(test-calibration_test(*coarse[-2:])))
    print("   K        A+          A-        min(.003)    max(.003)    1% tolerance")
    for row in zip(carriers,*test):
        print("%4d     %10.7f  %10.7f  %11.8f  %11.8f    %s" % (*row[:-1], ('%.8f'%row[-1] if row[-1]>=0 else 'none')))
    print("max change calibration %.3g" % delta)
    assert delta < 1.e-7
