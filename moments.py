"""Advance four stored observer-moment components, including continuum cap inputs."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from geometry import angular_integrals,background,grid_points,fluxes,step,direction
from independent import reconstruct,OutsideTileDomain
from cap_stream import from_moments,cap_tiles,cap_matrix


def tile_third(nmu,nphi):
    x,w=leggauss(12)
    z=np.arccos(np.linspace(-1,1,nmu+1))
    ph=np.linspace(0,2*np.pi,nphi+1)
    t=(z[:-1,None]+z[1:,None]+(z[:-1,None]-z[1:,None])*x)/2
    p=(ph[:-1,None]+ph[1:,None]+np.diff(ph)[:,None]*x)/2
    t,p=np.broadcast_arrays(t[:,None,:,None],p[None,:,None,:])
    l=direction(np.cos(t),p)
    weights=-np.diff(z)[:,None,None,None]*np.pi/(2*nphi)*np.sin(t)*w[None,None,:,None]*w
    return np.einsum('ijkl,ijkla,ijklb,ijklc->ijabc',weights,l,l,l)


def pressure_and_third(z,cap,angles,third):
    if cap is None:
        return (np.einsum('ij,ijkl->kl',z,angles[...,1:,1:])/(4*np.pi),
                np.einsum('ij,ijklm->klm',z,third)/(4*np.pi))
    off,scale,h,e=cap
    t=1-2*h
    a1,a3=(1-t*t)/4,(1-t**4)/8
    proj=np.eye(3)-np.outer(e,e)
    T=a3*np.einsum('i,j,k->ijk',e,e,e)
    mix=np.einsum('i,jk->ijk',e,proj)
    T+=(a1-a3)/2*(mix+mix.transpose(1,0,2)+mix.transpose(1,2,0))
    return off*np.eye(3)/3+scale*cap_matrix(h,e)[1:,1:],scale*T


def witness(u,v,angles):
    weighted=angles@np.r_[1,v]
    W=weighted.reshape(-1,4)/(4*np.pi)
    # Try the entropy solve first. Infeasibility invokes the continuum-domain branch.
    try:
        z=reconstruct(W,u)
        if np.allclose(W.T@z,u,rtol=0,atol=2e-12):
            return z.reshape(angles.shape[:2]),None
    except OutsideTileDomain:
        pass
    return None,from_moments(u,v)


def donor(u,v,vn,angles,third):
    z,cap=witness(u,v,angles)
    whole=angles@np.r_[1,vn]
    K,Q=pressure_and_third(z,cap,angles,third)
    if cap is None:
        return z,z[...,None]*whole,K,Q,False
    off,scale,h,e=cap
    tiles=cap_tiles(*angles.shape[:2],h,e)
    old=angles@np.r_[1,v]
    capold=tiles@np.r_[1,v]
    capnew=tiles@np.r_[1,vn]
    recovered=(off*old+scale*capold).sum(axis=(0,1))/(4*np.pi)
    if not np.allclose(recovered,u,rtol=0,atol=2e-10):
        raise ValueError("Cut-tile integration misses the requested moments")
    p=np.clip(off+scale*capold[...,0]/old[...,0],0,1)
    q=np.clip(off+scale*capnew[...,0]/whole[...,0],0,1)
    factor=np.ones_like(p)
    lower,higher=p<q,p>q
    factor[lower]=p[lower]/q[lower]
    factor[higher]=(1-p[higher])/(1-q[higher])
    retained=(np.where(higher,1-factor,0)+factor*off)[...,None]*whole+(factor*scale)[...,None]*capnew
    return p,retained,K,Q,True


def advance(t,dt,u,shape,edges,lower,upper):
    angles=angular_integrals(*shape[-2:])
    third=tile_third(*shape[-2:])
    old,new,faces,en=fluxes(t,dt,shape,edges,angles)
    xyz=grid_points(shape)[0][:,:,:,0,0]
    v,vn=background(t,xyz)[3],background(t+dt,xyz)[3]
    ng=len(edges)-1
    means=np.empty(shape+(ng,))
    saved=np.empty(shape+(ng,4))
    K=np.empty(u.shape[:-1]+(3,3))
    Q=np.empty(u.shape[:-1]+(3,3,3))
    ncap=0
    for ix in np.ndindex(shape[:3]):
        for group in range(ng):
            sel=ix+(slice(None),slice(None),group)
            key=ix+(group,)
            means[sel],saved[sel],K[key],Q[key],cap=donor(u[key],v[ix],vn[ix],angles,third)
            ncap+=int(cap)
    moved,net,cfl=step(means,old,new,faces,en,edges,lower,upper)
    outgoing=sum(np.maximum(np.roll(b,-1,axis=i),0)+np.maximum(-b,0) for i,b in enumerate(faces))
    outgoing+=np.maximum(en[...,1:],0)+np.maximum(-en[...,:-1],0)
    vol=np.diff(edges**3)/3
    stay=(old[...,0,None]*vol-outgoing)/(new[...,0,None]*vol)
    whole=np.einsum('abci,klji->abcklj',np.concatenate((np.ones(vn.shape[:-1]+(1,)),vn),axis=-1),angles)
    updated=((moved-stay*means)[...,None]*whole[...,None,:]+stay[...,None]*saved).sum(axis=(3,4))/(4*np.pi)
    return updated,K,Q,ncap,net,cfl


if __name__=="__main__":
    shape=(2,2,2,4,6)
    edges=np.array([.5,1.3,2.4])
    t=.19
    xyz=grid_points(shape)[0][:,:,:,0,0]
    v=background(t,xyz)[3]
    base=np.concatenate((np.ones(v.shape[:-1]+(1,)),v/3),axis=-1)
    u=np.stack((.17*base,.73*base),axis=-2)
    e=np.array([2.,-3.,4.])/np.sqrt(29)
    u[0,0,0,0]=cap_matrix(.317,e)@np.r_[1,v[0,0,0]]
    first,K,Q,ncap,net,cfl=advance(t,.025,u,shape,edges,.2,.3)
    assert ncap==1 and np.max(abs(np.einsum('...iij->...j',Q)[0,0,0,0]-.317*(1-.317)*e))<1e-10
    second,_,_,n2,_,_=advance(t+.025,.025,first,shape,edges,.2,.3)
    assert np.min(second[...,0])>0 and np.max(second[...,0])<1
    print(f"Only four persistent components: 2 steps, cap fallbacks {ncap},{n2}; computed all 9 pressure and 27 third entries per group.")

    # Construct the almost full cap independently by subtracting a small hole.
    key=(0,0,0,0)
    local_v=v[0,0,0]
    hole=cap_matrix(.001,-e)
    u[key]=base[0,0,0]-hole@np.r_[1,local_v]
    off,scale,h,axis=from_moments(u[key],local_v)
    recovered=off*base[0,0,0]+scale*(cap_matrix(h,axis)@np.r_[1,local_v])
    defect=np.max(abs(recovered-u[key]))
    assert defect<2e-12 and abs(h-.999)<2e-12 and np.linalg.norm(axis-e)<2e-10
    updated,K,Q,ncap,net,cfl=advance(t,.025,u,shape,edges,.2,.3)
    assert ncap==1 and 0<cfl<=1 and np.all(np.isfinite(updated))
    assert np.allclose(K[key],np.eye(3)/3-hole[1:,1:],rtol=0,atol=2e-12)
    assert np.allclose(np.einsum('iij->j',Q[key]),.999*.001*e,rtol=0,atol=2e-12)
    angles=angular_integrals(*shape[-2:])
    old,new,_,_=fluxes(t,.025,shape,edges,angles)
    def number(state,weights):
        capacity=weights[...,0].sum(axis=(3,4))
        return np.sum(state[...,0]*capacity[...,None]*np.diff(edges**3)/3)
    initial=number(u,old)
    error=abs(number(updated,new)-initial+net)/initial
    assert error<2e-12
    next_v=background(t+.025,xyz)[3]
    for cell in np.ndindex(updated.shape[:-1]):
        z,cap=witness(updated[cell],next_v[cell[:3]],angles)
        if cap is None:
            assert z.min()>=-2e-12 and z.max()<=1+2e-12
    print(f"Area 0.999, axis (2,-3,4)/sqrt(29): CFL={cfl:.4f}, "
          f"max four-moment defect={defect:.2e}, relative number error={error:.2e}.")
