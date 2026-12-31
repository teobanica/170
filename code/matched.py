"""Wave powers and the work reading at a common Mach profile in the 140 Hz guide.

Run beside guide.py, rubidium.py, scattering.py and width.py. The independent
variable x is GX/c_h. For the second law we keep M(x) from the Lieb-Liniger
profile and redetermine the potential and the current using the inside fit.
The comparison concerns two separate zero-temperature equations of state.
"""
from rubidium import calibration, make_solver, powers
from width import radial, u_i, c_i, u_o, c_o, M_left
from guide import background_profile, frequencies, nu0
from scattering import bump, gauss, primitive
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

K = np.array([16., -16.])
mach = np.array([.5, u_o/c_o])


def states(order, modes, degree):
    gas = make_solver(order)
    j, left, sonic, right = calibration(gas)
    ref, A, B, V, end, _, _, _ = background_profile(gas, left, sonic, right, j, degree)

    # s = -log M. Integrate ds/dQ, imposing s(Q_h) = 0 without subtraction
    # of two nearly equal values when x is close to zero.
    t = B+A*np.cos(np.arange(degree+1)*np.pi/degree)
    ds = [(g.alpha+1)/g.c for g in (gas(sonic.Q+r) for r in t)]
    domain = [B-A, B+A]
    dsdQ = Chebyshev.fit(t, ds, degree, domain=domain)
    sdQ = dsdQ.integ(lbnd=0)//Chebyshev([B,A], domain=domain)
    assert abs(V*dsdQ(0)-1.) < 1.e-9
    xg, wg = gauss(96)
    wg /= primitive(1.,128)

    # Radial sound law at fixed J_i, obtained by matching the inside speeds.
    law = radial(modes)

    def root(f):
        return law(brentq(lambda y: f(*law(y)), .01, .5, xtol=2.e-15))

    J = u_i*root(lambda n,c: c-c_i)[0]

    def at(m):
        return root(lambda n,c: m*n*c-J)

    nh, ch = at(1.)
    a, b = -np.log(M_left), -np.log(mach[0])
    nodes = (a+b)/2+(b-a)/2*np.cos(np.arange(degree+1)*np.pi/degree)
    logc = Chebyshev.fit(nodes,[np.log(at(np.exp(-s))[1]/ch) for s in nodes],degree)
    logc -= logc(0.)
    slope = logc.deriv()

    def adjusted(x):
        z = x/end
        y = z*(wg@bump(z*xg))
        r = y*(A+B*y)
        s = r*sdQ(r)
        ds_dx = dsdQ(r)*(A+2*B*y)*(V/A)*bump(z)
        v = logc(s)
        c = np.exp(v)
        w, iz = -c*np.expm1(-s), -1/(c*(1+np.exp(-s)))
        return w, iz, (.5-slope(s))*ds_dx, np.exp(.5*s-v)

    def endpoint(m):
        n,c = at(m)
        return .5*np.log(n*ch/(nh*c))

    def LL(m):
        point = gas(brentq(lambda Q: m*gas(Q).n*gas(Q).c-j, 50., 125.))
        return np.log(point.d/sonic.d)

    print('d_0 %.9f, radial J_i %.6f/s, radial c_h %.9f mm/s' % (end,J,1.e3*ch))
    print('M_R', *('%13.9f'%m for m in mach))
    print('GP ', *('%13.9f'%r for r in np.tanh(np.log(mach)/6)**2))
    predictions = []
    for name, f in [('LL ', LL), ('rad', endpoint)]:
        zero = np.array([powers(f(M_left),f(m)) for m in mach])
        print(name, *('%13.9f'%r for r in zero[:,0]))
        predictions.append(zero)

    def mach_number(bg,x):
        w,iz,_,_ = bg(x)
        return (1+w*iz)/(1-w*iz)

    mismatch = max(abs(mach_number(ref,x)-mach_number(adjusted,x))
                   for x in np.linspace(-end,end,101))
    print('max absolute Mach discrepancy %.3g' % mismatch)
    assert mismatch < 1.e-8
    return (ref,adjusted), end, np.array(predictions)


def waves(bg, end, tol, start, order):
    """Incident and driven columns. Compute the work from the density integral."""
    m = len(frequencies)
    omega = np.r_[frequencies,nu0,nu0]
    seed = np.zeros((2,len(omega)),complex)
    seed[1,:m] = 1.
    slope = np.array([bg(0.)[2]*seed[1], -.5j*omega*seed[1]])
    slope[:,m:] = -.5j*K
    slope[0] /= 1-1j*omega

    def rhs(x,z):
        w,iz,l,q = bg(x)
        p,u = z.reshape(2,-1)
        res = np.array([1j*omega*p/w+l*u, 1j*omega*iz*u+l*p])
        if abs(x) < 1:
            y = 1-x*x
            res[:,m:] -= q/2*np.exp(-8*x*x/y+1j*K*x)*(1j*K-16*x/y**2)
        return res.ravel()

    X,weight = gauss(order)
    assert min(X) > start and end > 1

    def shoot(sign):
        x0 = sign*start
        out = solve_ivp(rhs,(x0,sign*end),(seed+x0*slope).ravel(),
                        method="DOP853",rtol=tol,atol=tol/100,
                        t_eval=sign*np.r_[X,end])
        assert out.success
        return out.y.reshape(2,len(omega),-1)

    R,L = shoot(1),shoot(-1)
    incident = abs(np.array([R[0,:m,-1],L[1,:m,-1],L[0,:m,-1]])/R[1,:m,-1])**2
    assert np.max(abs(incident[0]+incident[1]-incident[2]-1)) < 1.e-9
    i = np.flatnonzero(frequencies==nu0)[0]
    corr = -R[1,m:,-1]/R[1,i,-1]
    R,L = (arm[:,m:,:]+arm[:,i:i+1,:]*corr[None,:,None] for arm in (R,L))
    assert np.max(abs(R[1,:,-1])) < 1.e-12
    power = abs(R[0,:,-1])**2
    flux = power+abs(L[1,:,-1])**2-abs(L[0,:,-1])**2
    overlap = np.zeros(2,complex)
    for sign,arm in [(1,R),(-1,L)]:
        w,iz,_,q = np.array([bg(x) for x in sign*X]).T
        density = q*(arm[0,:,:-1]/w-arm[1,:,:-1]*iz)
        potential = np.exp(-8*X**2/(1-X**2)+1j*sign*K[:,None]*X)
        overlap += (density*np.conj(potential))@weight
    work = -nu0*overlap.imag
    mismatch = max(abs(work-flux))
    assert mismatch < 1.e-8 and np.all(work*K>0)
    ratio = power[1]/power[0]
    b = -ratio*work[0]/work[1]
    print('K 16  work+ %.10f  work- %.10f  P-/P+ %.10f  b %.10f' % (*work,ratio,b))
    print('max absolute work vs flux discrepancy %.3g' % mismatch)
    return incident, np.r_[work,ratio,b]


def run(order, modes, degree, tol, start, quadrature):
    print('LL order %d, Laguerre modes %d, degree %d' % (order,modes,degree))
    print('rtol %.1g, start %.1g, work nodes per half %d' % (tol,start,quadrature))
    profiles,end,zero = states(order,modes,degree)
    rows = []
    drives = []
    for name,bg,z in zip(('Lieb-Liniger','radial GP'),profiles,zero):
        print(name)
        inc, drive = waves(bg,end,tol,start,quadrature)
        assert np.max(abs(inc[:,0]-z[0])) < 1.e-9
        rows.append(inc)
        drives.append(drive)
    print('        Lieb-Liniger                              radial GP')
    print(' nu      reflected      fast           slow        reflected      fast           slow')
    for row in zip(frequencies,*rows[0],*rows[1]):
        print('%5.3f' % row[0]+''.join('%14.10f'%p for p in row[1:]))
    print('relative reflection change at nu=1/2: %.6f percent' %
          (100*(rows[1][0,frequencies==nu0][0]/rows[0][0,frequencies==nu0][0]-1)))
    print('relative work reading change: %.6f percent' %
          (100*(drives[1][-1]/drives[0][-1]-1)))
    return zero,np.array(rows),np.array(drives)


if __name__ == '__main__':
    coarse = run(1536,18,18,1.e-10,1.e-8,160)
    fine = run(2048,30,26,2.e-12,1.e-10,320)
    diffs = tuple(np.max(abs(a-b)) for a,b in zip(coarse,fine))
    print('max absolute changes, endpoints %.3g, incident %.3g, drive %.3g' % diffs)
    assert max(diffs) < 1.e-8
