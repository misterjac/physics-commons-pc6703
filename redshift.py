"""Energy advection for homogeneous FLRW redshift and inhomogeneous group occupancy."""
import numpy as np


def run(n):
    k=.25
    final=.4
    edges=np.geomspace(.25,8.,n+1)
    vol=np.diff(edges**3)/3
    x,w=np.polynomial.legendre.leggauss(8)
    q=(edges[1:,None]+edges[:-1,None])/2+np.diff(edges)[:,None]*x/2
    quad=np.diff(edges)[:,None]*w*q*q/2
    def profile(e):
        return 1/(1+np.exp(2*(e-2.)))
    f=(quad*profile(q)).sum(axis=1)/vol
    dt0=.25*np.min(np.diff(np.log(edges)))/k
    steps=int(np.ceil(final/dt0))
    dt=final/steps
    for i in range(steps):
        old=np.exp(3*k*i*dt)
        new=np.exp(3*k*(i+1)*dt)
        eflux=-(new-old)*edges**3/3
        inflow=profile(edges[-1]*np.exp(k*(i+.5)*dt))
        f=(old*vol*f-np.diff(eflux*np.r_[f,inflow]))/(new*vol)
        assert np.min(f)>=0 and np.max(f)<=1
    exact=(quad*profile(q*np.exp(k*final))).sum(axis=1)/vol
    return np.dot(vol,abs(f-exact))/np.dot(vol,exact)


if __name__=="__main__":
    err=[run(n) for n in (24,48,96)]
    assert err[2]<.6*err[1] and err[1]<.6*err[0]
    print("FLRW number-weighted relative L1 energy-group errors for 24, 48, 96 bins:",*(f"{v:.6f}" for v in err))
