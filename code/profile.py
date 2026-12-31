"""Generate the manuscript's two-panel 87Rb figure in physical units.

Run python3 profile.py from the code directory. The first panel uses the
exactly prescribed profile of guide.py. The curves in the second panel
use signed energies from rubidium.py and no driven-wave approximation.
"""
from rubidium import make_solver, calibration, ell, vg
from scattering import primitive
from pathlib import Path
from scipy.optimize import brentq
import numpy as np


def data(order, degree):
    gas = make_solver(order)
    j, left, sonic, right = calibration(gas)
    ch = sonic.c
    A = (right.Q-left.Q)/2
    B = (right.Q+left.Q)/2-sonic.Q
    V = ch/(1+sonic.alpha)
    d = A/(V*primitive(1.,128))
    t = B+A*np.cos(np.arange(degree+1)*np.pi/degree)
    n,c = np.array([(g.n,g.c) for g in (gas(sonic.Q+r) for r in t)]).T
    # Position in mm for W=0.5 mm. All velocities shown in mm/s.
    X = np.linspace(-.9,.9,241)
    y = primitive(np.clip(2*X/d,-1.,1.),128)/primitive(1.,128)
    s = y*(A+B*y)
    curves = [np.polynomial.Chebyshev.fit(t,v,degree)(s)*vg*1000 for v in (c,j/n)]
    K = np.linspace(0,64,129)

    def spectrum(k, sign):
        if k == 0:
            return 0.
        p = ell*k/.0005
        a = brentq(lambda z: sign*sonic.signed(sign*z)[0]-p,0,4)
        return sonic.signed(sign*a)[1]*k/(.5*ch*p)
    energies = [np.array([spectrum(k,sign) for k in K]) for sign in (+1,-1)]
    return X,np.array(curves),K,np.array(energies)


def draw(X, speeds, K, energies):
    lines = []
    put = lines.append
    put(r'\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize,line join=round,line cap=round]')
    for side in range(2):
        put(r'\begin{scope}[xshift=%.2fcm]'%(7.76*side))
        if side == 0:
            x=lambda z: 6.24*(z+.9)/1.8
            y=lambda t: 3.9*(t-.2)/.9
            xs,ys=[-.8,-.4,0,.4,.8],[.2,.4,.6,.8,1.]
            xx,zz=X,speeds
            names=[r'$c$',r'$u$']
            axis=r'$X$ in mm'
            header=r'Speed in mm/s'
        else:
            x=lambda z: 6.24*z/64
            y=lambda t: 3.9*t/1.5
            xs,ys=[0,16,32,48,64],[0,.5,1,1.5]
            xx,zz=K,energies
            names=[r'$+$',r'$-$']
            axis=r'$K$'
            header=r'$E(\pm\hbar K/W)/(\hbar\omega)$'
        put(r'\draw[black!20] (0,0) rectangle (6.24,3.9);')
        for z in xs:
            put(r'\draw[black!13] (%.5f,3.9) -- (%.5f,0) node[below,black] {$%g$};'%(x(z),x(z),z))
        for t in ys:
            put(r'\draw[black!13] (6.24,%.5f) -- (0,%.5f) node[left,black] {$%g$};'%(y(t),y(t),t))
        put(r'\node at (3.12,-.72) {%s};'%axis)
        put(r'\node at (3.12,4.24) {%s};'%header)
        if side == 0:
            put(r'\draw[black!50,dashed] (3.12,0) -- (3.12,3.9);')
        else:
            put(r'\draw[black!55,dashed] (0,2.60) -- (6.24,2.60);')
        for i,style in enumerate(('sea','berry,dashed')):
            put(r'\draw[%s,line width=1.1pt] plot coordinates {'%style)
            for s,t in zip(xx,zz[i]):
                put('(%.5f,%.5f)'%(x(s),y(t)))
            put('};')
            a,b=(4.55,3.41-.47*i) if side==0 else (.49,3.49-.48*i)
            put(r'\draw[%s,line width=1.1pt] (%.2f,%.2f) -- (%.2f,%.2f) node[right,black] {%s};'%(style,a,b,a+.57,b,names[i]))
        if side == 0:
            put(r'\fill[night] (3.12,%.5f) circle (1.7pt);'%y(speeds[0,len(X)//2]))
        put(r'\end{scope}')
    put(r'\end{tikzpicture}')
    Path('profile-plot.tex').write_text('\n'.join(lines)+'\n',encoding='ascii')


if __name__ == '__main__':
    a = data(1536,18)
    b = data(2048,26)
    errors = [abs(a[i]-b[i]).max() for i in [1,3]]
    print("order 1536 to 2048, degree 18 to 26, W=0.5 mm")
    print("speeds max change (mm/s) %.4g, energy ratios max change %.4g" % tuple(errors))
    assert max(errors)<1.e-7
    draw(*b)
