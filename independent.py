"""Multi-group transport, four-variable angular reconstruction and endpoint checks."""
import numpy as np
from scipy.special import expit
from scipy.optimize import linprog
from geometry import angular_integrals,grid_points,fluxes,weights,step,rates


class OutsideTileDomain(ValueError):
    """The desired four-moment vector has no bounded tile-constant realization."""


def reconstruct(W,target):
    # W rows are patch integrals of the boosted four features. Normalize to avoid cell-size scaling.
    scale=W[:,0].sum()
    W=W/scale
    target=target/scale
    if np.all(target==0):
        return np.zeros(len(W))
    if np.array_equal(target,W.sum(axis=0)):
        return np.ones(len(W))
    phi=W/W[:,:1]
    lam=np.zeros(W.shape[1])
    for _ in range(35):
        q=expit(phi@lam)
        residue=target-W.T@q
        if np.max(abs(residue))<2e-13:
            return q
        h=W.T@((q*(1-q))[:,None]*phi)
        try:
            increment=np.linalg.solve(h,residue)
        except np.linalg.LinAlgError:
            break
        accepted=False
        for damping in (1,.5,.25,.125,.0625,.03125,.015625):
            newlam=lam+damping*increment
            if np.linalg.norm(target-W.T@expit(phi@newlam))<np.linalg.norm(residue):
                lam=newlam
                accepted=True
                break
        if not accepted:
            break
    ans=linprog(np.linspace(0,1,len(W))**2,A_eq=W.T,b_eq=target,bounds=(0,1),
                method='highs',options={'primal_feasibility_tolerance':1e-10})
    if ans.status==2:
        raise OutsideTileDomain(ans.message)
    if not ans.success or np.max(abs(W.T@ans.x-target))>=2e-9:
        raise RuntimeError("The angular moment solve failed its residual check.")
    return ans.x


def project(f,w):
    out=np.empty_like(f)
    err=0.
    for ix in np.ndindex(f.shape[:3]):
        W=w[ix].reshape(-1,4)
        spectrum=f[ix].reshape(len(W),-1)
        for group in range(f.shape[-1]):
            u=W.T@spectrum[:,group]
            z=reconstruct(W,u)
            err=max(err,np.max(abs(W.T@z-u))/W[:,0].sum())
            out[ix+(slice(None),slice(None),group)]=z.reshape(f.shape[3:5])
    return out,err


def test_transport():
    shape=(4,3,3,6,8)
    angles=angular_integrals(*shape[-2:])
    edges=np.geomspace(.45,3.8,7)
    x,mu,phi=grid_points(shape)
    f=np.clip(
        .53+.28*np.cos(phi+mu+x[...,1])[...,None]+.35*np.sin(1.7*edges[:-1]+x[...,2,None]),0,1)
    worst=fill=conserve=0.
    t,dt=.19,.035
    for _ in range(5):
        old,new,faces,en=fluxes(t,dt,shape,edges,angles)
        f,pe=project(f,old)
        moved,net,cfl=step(f,old,new,faces,en,edges,.2,.3)
        w=np.diff(edges**3)/3
        res=(moved*new[...,0,None]*w).sum()-(f*old[...,0,None]*w).sum()+net
        conserve=max(conserve,abs(res)/((f*old[...,0,None]*w).sum()))
        f,pe2=project(moved,new)
        worst=max(worst,pe,pe2)
        assert f.min()>=-1e-12 and f.max()<=1+1e-12
        full,_,_=step(np.ones_like(f),old,new,faces,en,edges,1.,1.)
        empty,_,_=step(np.zeros_like(f),old,new,faces,en,edges,0.,0.)
        fill=max(fill,abs(full-1).max(),abs(empty).max())
        t+=dt
    assert fill<1e-13 and conserve<1e-13 and worst<3e-13
    print(f"3D x 3D momentum, 5 moving-frame steps: states={f.size}, max endpoint defect={fill:.2e}, number budget={conserve:.2e}, reconstruction={worst:.2e}, last CFL={cfl:.4f}")
    # Deliberately choose a saturated exposed face, where the entropy dual has no finite optimum.
    W=new[0,0,0].reshape(-1,4)
    saturated=(W[:,1]/W[:,0]>.24).astype(float)
    witness=reconstruct(W,W.T@saturated)
    assert np.max(np.abs(witness-saturated))<1e-7
    print("Saturated angular face recovered; minimum and maximum:",round(witness.min(),7),round(witness.max(),7))


def test_energy_connection():
    # Compare independently evaluated geodesic energy drift with the conservative divergence reconstruction.
    results=[]
    for shape in [(4,4,4,6,8),(8,8,8,12,16)]:
        angles=angular_integrals(*shape[-2:])
        edges=np.array([.5,1.])
        t,dt=.12,.001
        old,new,_,ef=fluxes(t,dt,shape,edges,angles)
        x,mu,phi=grid_points(shape)
        _,_,move=rates(t+dt/2,x,mu,phi)
        actual=ef[...,-1]/(dt*(old[...,0]+new[...,0])/2)
        # Compare away from the polar chart's two end cells on each grid.
        mask=np.abs(mu)<.7
        results.append(np.sqrt(np.mean((actual[mask]-move[...,0][mask])**2)))
    assert results[1]<.5*results[0]
    print("Energy-drift RMS vs canonical geodesics on two grids:",*(f"{v:.6f}" for v in results))


if __name__=="__main__":
    test_transport()
    test_energy_connection()
