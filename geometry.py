"""Full six-dimensional phase-volume update, benchmark metric and moving tetrad."""
import numpy as np


def background(t,x):
    phases=np.array([.2,1.3,2.1])
    s=1.+.13*np.sin(x+t+phases)+.05*np.cos(np.roll(x,1,axis=-1)-.6*t)
    lapse=1.+.1*np.cos(x[...,0]+x[...,2]-.5*t)
    shift=.06*np.sin(x+phases+t)
    v=.20*np.sin(np.roll(x,-1,axis=-1)+phases-.7*t)+.06*np.cos(x+t)
    gamma=1/np.sqrt(1-(v*v).sum(axis=-1))
    return s,lapse,shift,v,gamma


def direction(mu,phi):
    sine=np.sqrt(np.maximum(0,(1-mu)*(1+mu)))
    return np.stack((sine*np.cos(phi),sine*np.sin(phi),mu),axis=-1)


def momentum(t,x,mu,phi):
    scale,_,_,v,g=background(t,x)
    l=direction(mu,phi)
    dot=(l*v).sum(axis=-1)
    factor=g+g*g/(1+g)*dot
    return scale*(l+factor[...,None]*v)


def ham(t,x,p):
    scale,lapse,shift,_,_=background(t,x)
    return lapse*np.linalg.norm(p/scale,axis=-1)-(p*shift).sum(axis=-1)


def tangent_rates(t,x,mu,phi):
    """Return D, X and (a, theta_dot, sin(theta)*phi_dot) in a regular frame."""
    s,lapse,shift,v,g=background(t,x)
    p=momentum(t,x,mu,phi)
    speed=lapse[...,None]*p/s**2/np.linalg.norm(p/s,axis=-1)[...,None]-shift
    eps=1e-5
    rhs=-(momentum(t+eps,x,mu,phi)-momentum(t-eps,x,mu,phi))/(2*eps)
    for i in range(3):
        off=eps*np.eye(3)[i]
        rhs[...,i]-=(ham(t,x+off,p)-ham(t,x-off,p))/(2*eps)
        rhs-=speed[...,i,None]*(momentum(t,x+off,mu,phi)-momentum(t,x-off,mu,phi))/(2*eps)
    sine=np.sqrt((1-mu)*(1+mu))
    et=np.stack((mu*np.cos(phi),mu*np.sin(phi),-sine),axis=-1)
    ep=np.stack((-np.sin(phi),np.cos(phi),np.zeros_like(phi)),axis=-1)
    def boosted(u):
        return s*(u+(g*g/(1+g)*(u*v).sum(axis=-1))[...,None]*v)
    mat=np.stack((p,boosted(et),boosted(ep)),axis=-1)
    move=np.linalg.solve(mat,rhs[...,None])[...,0]
    density=s.prod(axis=-1)*g*(1+(v*direction(mu,phi)).sum(axis=-1))
    return density,speed,move


def rates(t,x,mu,phi):
    """Chart rates at interior points only."""
    density,speed,move=tangent_rates(t,x,mu,phi)
    sine=np.sqrt((1-mu)*(1+mu))
    if np.any(sine==0):
        raise ValueError("The pole has no azimuthal coordinate rate")
    move[...,1]*=-sine
    move[...,2]/=sine
    return density,speed,move


def angular_face_average(t,x,mu,phi,i,nmu,nphi,order=6):
    """Average normal D*velocity over the transverse angular coordinate."""
    from numpy.polynomial.legendre import leggauss
    nodes,weights=leggauss(order)
    result=np.zeros_like(mu)
    if i==4:
        # Integral in dmu, from lower to upper mu. Changing to colatitude
        # cancels the 1/sin(theta) in phi_dot before any division occurs.
        edges=np.arccos(np.linspace(-1.,1.,nmu+1))
        mid=((edges[1:]+edges[:-1])/2)[:,None]
        half=((edges[:-1]-edges[1:])/2)[:,None]
        for node,w in zip(nodes,weights):
            m=np.broadcast_to(np.cos(mid+node*half),mu.shape)
            den,_,move=tangent_rates(t,x,m,phi)
            result+=w*den*move[...,2]
        return result*(half*nmu/2)
    if i!=3:
        raise ValueError("Expected an angular face")
    # Integrate the companion mu flux over its full phi arc as well.
    # At either pole mu_dot vanishes, independently of the tangent frame.
    sine=np.sqrt((1-mu)*(1+mu))
    for node,w in zip(nodes,weights):
        den,_,move=tangent_rates(t,x,mu,phi+node*np.pi/nphi)
        result-=w*den*move[...,1]
    return result*(sine/2)


def grid_points(shape,face=None):
    nx,ny,nz,nmu,nphi=shape
    spans=[2*np.pi]*3+[2.,2*np.pi]
    axes=[(np.arange(n)+(.0 if i==face else .5))*spans[i]/n-(1. if i==3 else 0.)
          for i,n in enumerate(shape)]
    z=np.meshgrid(*axes,indexing="ij")
    return np.stack(z[:3],axis=-1),z[3],z[4]


def angular_integrals(nmu,nphi):
    from numpy.polynomial.legendre import leggauss
    nodes,weights=leggauss(12)
    edges_mu=np.linspace(-1,1,nmu+1)
    edges_phi=np.linspace(0,2*np.pi,nphi+1)
    t0,t1=np.arccos(edges_mu[1:]),np.arccos(edges_mu[:-1])
    tt=(t0+t1)[:,None]/2+(t1-t0)[:,None]*nodes/2
    pp=(edges_phi[:-1]+edges_phi[1:])[:,None]/2+np.pi/nphi*nodes
    t,p=np.broadcast_arrays(tt[:,None,:,None],pp[None,:,None,:])
    l=direction(np.cos(t),p)
    z=np.concatenate((np.ones(t.shape+(1,)),l),axis=-1)
    w=(t1-t0)[:,None,None,None]/2*np.pi/nphi*np.sin(t)*weights[None,None,:,None]*weights
    return np.einsum('ijkl,ijkla,ijklb->ijab',w,z,z)


def weights(t,shape,angles):
    nx,ny,nz,_,_=shape
    x,_,_=grid_points(shape)
    s,_,_,v,g=background(t,x[:,:,:,0,0,:])
    z=np.concatenate((np.ones(g.shape+(1,)),v),axis=-1)
    W=np.einsum('abcj,klij->abckli',z,angles)
    return W*(s.prod(axis=-1)*g*((2*np.pi)**3/(nx*ny*nz)))[...,None,None,None]


def fluxes(t,dt,shape,edges,angles):
    dx=np.array([2*np.pi]*3+[2,2*np.pi])/shape
    geom=[]
    for i in range(5):
        x,mu,phi=grid_points(shape,i)
        if i<3:
            den,speed,_=tangent_rates(t+dt/2,x,mu,phi)
            avg=den*speed[...,i]
        else:
            avg=angular_face_average(t+dt/2,x,mu,phi,i,*shape[-2:])
        geom.append(avg*(dx.prod()/dx[i])*dt)
    w0,w1=weights(t,shape,angles),weights(t+dt,shape,angles)
    div=sum(np.roll(f,-1,axis=i)-f for i,f in enumerate(geom))
    energy=-(w1[...,0]-w0[...,0]+div)/3
    widths=np.diff(edges**3)/3
    faces=[f[...,None]*widths for f in geom]
    return w0,w1,faces,energy[...,None]*edges**3


def step(f,w0,w1,faces,ef,edges,left,right):
    widths=np.diff(edges**3)/3
    old=w0[...,0,None]*widths
    new=w1[...,0,None]*widths
    content=f*old
    out=np.zeros_like(f)
    for i,flux in enumerate(faces):
        up=np.where(flux>=0,np.roll(f,1,axis=i),f)
        transported=flux*up
        content-=np.roll(transported,-1,axis=i)-transported
        out+=np.maximum(np.roll(flux,-1,axis=i),0)+np.maximum(-flux,0)
    donor_lo=np.concatenate((np.full_like(f[...,:1],left),f),axis=-1)
    donor_hi=np.concatenate((f,np.full_like(f[...,:1],right)),axis=-1)
    eflux=ef*np.where(ef>=0,donor_lo,donor_hi)
    content-=np.diff(eflux,axis=-1)
    out+=np.maximum(ef[...,1:],0)+np.maximum(-ef[...,:-1],0)
    assert np.max(out/old)<=1
    return content/new,(eflux[...,-1]-eflux[...,0]).sum(),np.max(out/old)
