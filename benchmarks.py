"""Finite-energy radiating sphere and independent angular error tests from Garching."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import expit
from scipy.optimize import brentq
from independent import reconstruct

X,Q=leggauss(8)


def compare(mu,wt,f,boost,dilute):
    powers=mu[:,None]**np.arange(4)
    truth=powers.T@(wt*f)
    target=truth[:2]+boost*truth[1:3]
    edges=1-2*(1-np.linspace(0,1,257))**2
    mats=np.diff(edges[:,None]**np.arange(1,5),axis=0)/(2*np.arange(1,5))
    W=mats[:,:2]+boost*mats[:,1:3]
    if dilute:
        feature=W[:,1]/W[:,0]
        def moments(b):
            shape=np.exp(b*(feature-1))
            return W.T@shape
        def residual(b):
            y=moments(b)
            return y[1]/y[0]-target[1]/target[0]
        b=brentq(residual,-20,1e6)
        fitted=np.exp(b*(feature-1))*target[0]/moments(b)[0]
    else:
        fitted=reconstruct(W,target)
    closed=mats.T@fitted
    assert np.max(abs(W.T@fitted-target))/truth[0]<2e-8
    return (closed[2:]-truth[2:])/truth[0]


def quad(edges):
    left,right=edges[:-1],edges[1:]
    return (((right+left)[:,None]+(right-left)[:,None]*X)/2).ravel(),((right-left)[:,None]*Q/4).ravel()


def sphere():
    err=[]
    for r in (.25,.9,1.5,3):
        cut=np.sqrt(max(0,1-1/r**2))
        edges=np.unique(np.r_[np.linspace(-1,1,401),cut])
        mu,wt=quad(edges)
        disc=np.sqrt(np.maximum(0,1-r*r*(1-mu*mu)))
        path=r*mu+disc if r<1 else np.where(mu>cut,2*disc,0.)
        local=[]
        for energy in (.6,1.5,3.):
            f=expit(1.2-energy)*(-np.expm1(-energy**2*path))
            local.append(compare(mu,wt,f,.35,False))
        err.extend(local)
        print(f"sphere r/R={r:g}: max normalized errors K,J3",*(f"{v:.6f}" for v in np.max(np.abs(local),axis=0)))
    return err


def garching(folder):
    specs=[('61ms_11Msun','5156ddc2b4a40148b6d4b9c7172cb6f226d78a45c09a08d65e22b92a735b14d1','ce6961c745a98102add8c1edef73bd2bd82d76f1047361f081d0e741e5a174e5'),
           ('280ms_15Msun','bcc1e09fcacf3b3cc0c273e6607d1f3884033674b61e76e0ed480fc398ac81a2','b5de6a9b4a7ba7a52071000209e63d1b1154fe9216074d8772004da1a1452071')]
    for label,angular_digest,velocity_digest in specs:
        a=folder/f'angular_quantities_nue_{label}.dat'
        b=folder/f'velocity_{label}.dat'
        assert hashlib.sha256(a.read_bytes()).hexdigest()==angular_digest
        assert hashlib.sha256(b.read_bytes()).hexdigest()==velocity_digest
        data=np.loadtxt(a,skiprows=4)
        radii=np.unique(data[:,0])
        speed=np.loadtxt(b,skiprows=3)/2.99792458e10
        assert len(speed)==len(radii)
        for radius in (20,40,80,150,300):
            idx=np.argmin(abs(radii-radius))
            block=data[data[:,0]==radii[idx]]
            knots,inv=np.unique(block[:,1],return_inverse=True)
            profile=np.bincount(inv,weights=block[:,3])/np.bincount(inv)
            # Collapse repeated rounded directions; integrate their linear interpolant.
            mu,wt=quad(knots)
            f=np.interp(mu,knots,profile/profile.max())
            err=compare(mu,wt,f,speed[idx],True)
            print(f"{label} r_km={radii[idx]:.2f} beta={speed[idx]:.5f} dilute errors K,J3",*(f"{v:+.6f}" for v in err))


if __name__=="__main__":
    sphere()
    if len(sys.argv)>1:
        garching(Path(sys.argv[1]))
