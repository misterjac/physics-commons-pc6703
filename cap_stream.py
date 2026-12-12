"""One conservative moving-frame step from a continuum boundary point outside tile feasibility."""
import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy.integrate import quad_vec
from scipy.optimize import linprog
from geometry import grid_points,background,angular_integrals,fluxes,step


def cap_matrix(h,direction):
    e=direction
    tangent=h*h*(1-2*h/3)
    axial=h-2*tangent
    mat=np.empty((4,4))
    mat[0,0]=h
    mat[0,1:]=mat[1:,0]=h*(1-h)*e
    mat[1:,1:]=tangent*np.eye(3)+(axial-tangent)*np.outer(e,e)
    return mat


def from_moments(u,v):
    """Reconstruct the smaller of the occupied and vacant distributions."""
    full=np.r_[1.,v/3]
    if not np.all(np.isfinite(u)) or not 0 <= u[0] <= 1:
        raise ValueError("Invalid observer moments")
    if u[0] > .5:
        off,scale,h,e=_small_mass_cap(full-u,v)
        off, h, e = 1-off-scale, 1-h, -e
    else:
        off,scale,h,e=_small_mass_cap(u,v)
    recovered=off*full+scale*(cap_matrix(h,e)@np.r_[1.,v])
    if not np.allclose(recovered,u,rtol=0,atol=2e-12):
        raise ValueError("Continuum witness misses at least one of the four requested moments")
    return off,scale,h,e


def _small_mass_cap(u,v):
    # Numerical ray-ball construction of Titov (#373). Maxima in h are polynomial extrema.
    m,j=u[0],u[1:]
    center=m*v/3
    r=np.linalg.norm(j-center)
    if r<1e-14:
        return m,0.,.5,np.array([0.,0.,1.])
    if m == 0:
        raise ValueError("Zero occupation requires zero flux")
    ray=(j-center)/r
    B=Poly([0,0,1,-2/3])
    C=Poly([m,-2*m,1])
    def excess(distance):
        x=center+distance*ray
        poly=sum((x[k]-B*v[k])**2 for k in range(3))-C*C
        roots=poly.deriv().roots()
        points=[0.,1.]+[z.real for z in roots if abs(z.imag)<1e-9 and 0<z.real<1]
        # Select the largest squared excess, evaluating the difference
        # in factored form instead of the expanded polynomial.
        def squared_excess(h):
            length=np.linalg.norm(x-B(h)*v)
            return (length-C(h))*(length+C(h))
        h=max(points,key=squared_excess)
        return squared_excess(h),h
    left,right=0.,2*m
    for _ in range(55):
        mid=(left+right)/2
        if excess(mid)[0]<=0:
            left=mid
        else:
            right=mid
    h=excess(left)[1]
    normal=(center+left*ray-B(h)*v)/C(h)
    if left <= 0 or r > left+2e-12:
        raise ValueError("Flux outside the continuum moment domain")
    lam=min(r/left,1.)
    return (1-lam)*m,lam,h,normal/np.linalg.norm(normal)


def cap_tiles(nmu,nphi,h,e):
    if h > .5:
        return angular_integrals(nmu,nphi)-cap_tiles(nmu,nphi,1-h,-e)
    t=1-2*h
    phase=np.arctan2(e[1],e[0])
    amp=np.hypot(e[0],e[1])
    result=np.zeros((nmu,nphi,4,4))
    zz=np.linspace(-1,1,nmu+1)
    ph=np.linspace(-np.pi,np.pi,nphi+1)
    # Map outputs back to the equivalent geometry.py convention starting at phi=0.
    ph+=np.pi
    for i,(lo,hi) in enumerate(zip(zz,zz[1:])):
        for j,(start,end) in enumerate(zip(ph,ph[1:])):
            def integrand(z):
                rad=np.sqrt(max(0,1-z*z))
                rhs=t-z*e[2]
                if rhs>rad*amp:
                    return np.zeros((4,4))
                if rhs<=-rad*amp:
                    arcs=[(start,end)]
                else:
                    angle=np.arccos(np.clip(rhs/(rad*amp),-1,1))
                    arcs=[(max(start,phase-angle+2*np.pi*k),min(end,phase+angle+2*np.pi*k)) for k in (-1,0,1,2)]
                result=np.zeros((4,4))
                for p,q in arcs:
                    if q<=p:
                        continue
                    length=q-p
                    cs=np.sin(q)-np.sin(p)
                    sn=np.cos(p)-np.cos(q)
                    cc=length/2+(np.sin(2*q)-np.sin(2*p))/4
                    mixed=(np.sin(q)**2-np.sin(p)**2)/2
                    result+=np.array([[length,rad*cs,rad*sn,z*length],
                        [rad*cs,rad*rad*cc,rad*rad*mixed,rad*z*cs],
                        [rad*sn,rad*rad*mixed,rad*rad*(length-cc),rad*z*sn],
                        [z*length,rad*z*cs,rad*z*sn,z*z*length]])
                return result
            corners=[]
            for b in (amp,-amp,amp*np.cos(start-phase),amp*np.cos(end-phase)):
                for z in np.roots([b*b+e[2]**2,-2*t*e[2],t*t-b*b]):
                    if abs(z.imag)<1e-10 and lo<z.real<hi:
                        corners.append(z.real)
            result[i,j]=quad_vec(integrand,lo,hi,points=corners,epsabs=2e-11)[0]
    return result


if __name__=="__main__":
    shape=(2,2,2,4,6)
    ix=(0,0,0)
    t,dt=.19,.025
    edges=np.array([.5,1.3,2.4])
    W=angular_integrals(*shape[-2:])
    old,new,faces,en=fluxes(t,dt,shape,edges,W)
    x=grid_points(shape)[0][ix+(0,0)]
    v=background(t,x)[3]
    vn=background(t+dt,x)[3]
    e=np.array([2.,-3.,4.])/np.sqrt(29)
    h=.317
    u=cap_matrix(h,e)@np.r_[1,v]
    off,scale,hh,normal=from_moments(u,v)
    tiles=cap_tiles(*shape[-2:],hh,normal)
    assert np.max(abs(tiles.sum(axis=(0,1))/(4*np.pi)-cap_matrix(h,e)))<1e-9
    Wmat=np.einsum('...ij,j->...i',W,np.r_[1,v])/(4*np.pi)
    tile_feasible=linprog(np.zeros(24),A_eq=Wmat.reshape(-1,4).T,b_eq=u,bounds=(0,1),method='highs')
    assert not tile_feasible.success
    capold=np.einsum('...ij,j->...i',tiles,np.r_[1,v])
    capnew=np.einsum('...ij,j->...i',tiles,np.r_[1,vn])
    whole=(W@np.r_[1,vn])
    p=off+scale*capold[...,0]/(Wmat[...,0]*4*np.pi)
    q=off+scale*capnew[...,0]/whole[...,0]
    p,q=np.clip(p,0,1),np.clip(q,0,1)
    f=np.full(shape+(2,),.37)
    f[ix+(slice(None),slice(None),0)]=p
    moved,net,cfl=step(f,old,new,faces,en,edges,.2,.3)
    outgoing=sum(np.maximum(np.roll(b,-1,axis=i),0)+np.maximum(-b,0) for i,b in enumerate(faces))
    outgoing+=np.maximum(en[...,1:],0)+np.maximum(-en[...,:-1],0)
    vol=np.diff(edges**3)/3
    sel=ix+(slice(None),slice(None),0)
    stay=(old[ix][...,0]*vol[0]-outgoing[sel])/(new[ix][...,0]*vol[0])
    added=moved[sel]-stay*p
    mean_scale=np.ones_like(p)
    lower=p<q
    higher=p>q
    mean_scale[lower]=p[lower]/q[lower]
    mean_scale[higher]=(1-p[higher])/(1-q[higher])
    constant=added+stay*(mean_scale*off+np.where(higher,1-mean_scale,0))
    coeff=stay*mean_scale*scale
    assert min(constant.ravel())>-1e-12 and max((constant+coeff).ravel())<1+1e-12
    updated=(constant[...,None]*whole+coeff[...,None]*capnew).sum(axis=(0,1))/(4*np.pi)
    assert abs(updated[0]-np.sum(moved[sel]*whole[...,0])/(4*np.pi))<1e-13
    off2,s2,hh2,e2=from_moments(updated,vn)
    recovered=off2*np.r_[1,vn/3]+s2*cap_matrix(hh2,e2)@np.r_[1,vn]
    err=np.max(abs(recovered-updated))
    assert err<3e-10
    print(f"Oblique boundary cap outside 24-tile polytope: recovered input area={hh:.9f}, mix={scale:.9f}; cut integration verified.")
    print(f"Mapped and advanced into next tetrad: four-component reconstruction defect={err:.2e}, CFL={cfl:.4f}.")
