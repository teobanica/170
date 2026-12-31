"""Measure the work from the density quadrature and one right detector.

No negative-energy mode is used to form the work reading. A separate
end flux test verifies the sign, normalization and quadrature. The
density amplitudes refer to the regular driven Euler solution.
"""
from rubidium import h, mass, vg, make_solver, calibration
from tube import tube_states, flux, v0
from guide import background_profile
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre


carriers = np.array([4., 8., 12., 16., 20., 24., 32., 48., 64.])
nu = .5
target = np.exp(-2*np.pi*nu)


def run(wide, fine):
    gas = make_solver((1536,2048)[fine] if wide else (48,96)[fine])
    if wide:
        j, left, sonic, right = calibration(gas)
        speed, W = vg, .5e-3
    else:
        j = flux(gas(1.))
        left, sonic, right = tube_states(gas,j)
        speed, W = v0, .1e-3
    bg, A,B,V,end,ch,ell,iz = background_profile(
        gas,left,sonic,right,j,(18,26)[fine])
    assert end>1
    tol, start, order = [(1.e-10,1.e-8,160),(2.e-12,1.e-10,320)][fine]
    K = np.r_[carriers,-carriers]
    k = np.r_[0.,K]
    seed = np.zeros((2,len(k)),complex)
    seed[1,0] = 1.
    slope = np.array([V*ell(0)*seed[1]-.5j*k,1j*nu*iz(0)*seed[1]-.5j*k])
    slope[0] /= 1-1j*nu

    def rhs(x,z):
        w, invz, l, q = bg(x)
        p, u = z.reshape(2,-1)
        res = np.array([1j*nu*p/w+l*u, 1j*nu*invz*u+l*p])
        if abs(x)<1.:
            y = 1-x*x
            res[:,1:] -= q/2*np.exp(-8*x*x/y+1j*K*x)*(1j*K-16*x/y**2)
        return res.ravel()

    X,weight = roots_legendre(order)
    X,weight = (X+1)/2, weight/2
    assert min(X)>start

    def shoot(sign):
        x0 = sign*start
        out = solve_ivp(rhs,(x0,sign*end),(seed+x0*slope).ravel(),
                        method="DOP853",rtol=tol,atol=tol/100,
                        t_eval=sign*np.r_[X,end])
        assert out.success
        return out.y.reshape(2,len(k),-1)

    R,L = shoot(1),shoot(-1)
    # Cancel incidence. Per-run units q_h F0 for acoustic amplitudes,
    # n_h F0/c_h^2 for density, m q_h^2 F0^2 / 2 for power.
    corr = -R[1,1:,-1]/R[1,0,-1]
    R,L = (arm[:,1:,:]+arm[:,0:1,:]*corr[None,:,None] for arm in (R,L))
    assert np.max(abs(R[1,:,-1])) < 1.e-12
    power = abs(R[0,:,-1])**2
    net = power+abs(L[1,:,-1])**2-abs(L[0,:,-1])**2
    overlap = np.zeros(len(K),complex)
    for s,arm in [(1,R),(-1,L)]:
        w,iz0,l,q = np.array([bg(x) for x in s*X]).T
        density = q*(arm[0,:,:-1]/w-arm[1,:,:-1]*iz0)
        potential = np.exp(-8*X**2/(1-X**2)+1j*s*K[:,None]*X)
        overlap += (density*np.conj(potential))@weight
    work = -nu*overlap.imag
    mismatch = np.max(abs(work-net))
    assert mismatch<1.e-7 and np.all(work*K>0)
    up,um = np.split(power,2)
    tp,tm = np.split(work,2)
    lp,lm = np.split(overlap.real/overlap.imag,2)
    ratio = -tp*um/(tm*up)
    # Exact sonic density coefficient from the regular Taylor data.
    sonic_amp = (V*ell(0)*corr-.5j*K)/(1-1j*nu)+corr/2
    maxamp = np.max(np.split(abs(sonic_amp),2),axis=0)
    mhz = .01*mass*(ch*speed)**2/(h*maxamp)
    # Reading if the time reference of the density is shifted.
    t = np.tan(.001)
    shifted = ratio*(1+lp*t)/(1+lm*t)
    assert np.allclose(shifted,-um/up*np.split((overlap*np.exp(.001j)).imag,2)[0]/
                       np.split((overlap*np.exp(.001j)).imag,2)[1])
    d = np.pi*left.c/ch*((j/(left.n*left.c))**2-1)*W/nu
    sinc = abs(np.sinc(.0001/d))
    cond = np.sqrt((1+sinc)/(1-sinc))
    if fine:
        print("140 Hz" if wide else "42 kHz")
        print("end/W %.9f, orthogonal length %.6f mm, cond(100 um) %.6f" %
              (end,1.e3*d,cond))
        print("work vs signed flux max absolute discrepancy %.3g" % mismatch)
        print(" K   work+       work-       power ratio  work reading  rel %      lambda+   lambda-   shifted      Hz(1%)")
        for row in zip(carriers,tp,tm,um/up,ratio,100*(ratio/target-1),lp,lm,shifted,mhz):
            print("%2d %11.8f %11.8f %11.8f %13.10f %9.5f %10.5f %9.5f %11.8f %11.7f"%row)
    return np.array([tp,tm,um/up,ratio,lp,lm,shifted,mhz])


if __name__=="__main__":
    for wide in (True,False):
        a,b = run(wide,0),run(wide,1)
        print("max absolute change in work %.4g, ratios %.4g, phase slopes %.4g, amplitude %.4g"%
              tuple(np.max(abs(a[i]-b[i])) for i in [slice(0,2),slice(2,4),slice(4,6),7]))
        assert abs(b[3,-1]-target)<2e-6
        assert np.max(abs(a-b))<1e-6
