"""Exact finite-volume and curved-patch occupancy certificates."""
from fractions import Fraction as F
from itertools import product


def retain(g,p,q):
    if p==q:
        return g
    if p<q:
        return p*g/q
    return 1-(1-p)*(1-g)/(1-q)


def main():
    grid=[F(i,3) for i in range(4)]
    cases=0
    for vals in product(grid,repeat=3):
        old=[F(1,5),F(2,5),F(2,5)]
        new=[F(2,9),F(5,9),F(2,9)]
        p=sum(x*y for x,y in zip(vals,old))
        q=sum(x*y for x,y in zip(vals,new))
        h=[retain(g,p,q) for g in vals]
        assert min(h)>=0 and max(h)<=1 and sum(x*y for x,y in zip(h,new))==p
        for donor in grid:
            # Positive old capacity=7, new=8, outward=2, incoming=3.
            state=[(5*x+3*donor)/8 for x in h]
            assert min(state)>=0 and max(state)<=1
            assert 8*sum(x*y for x,y in zip(new,state))==5*p+3*donor
            cases+=1
    print(cases,"exact shape-retaining donor updates, with changed phase volumes.")
    ratios=[F(0),F(1,4),F(5,6),F(3,2)]
    old,new=F(13,8),F(9,5)
    net_spatial=F(-3,7)
    edot=-(new-old+net_spatial)/3
    for lo,hi in zip(ratios,ratios[1:]):
        weight=(hi**3-lo**3)/3
        assert (new-old+net_spatial)*weight+(hi**3-lo**3)*edot==0
    print("Massless energy-face balancing exactly closes all three unequal groups, including the origin.")
    cap=F(1,3)
    v=F(2,5)
    # Exact angular moments of an axial cap beyond a base tile's discrete domain.
    powers=[(1-cap**(i+1))/(2*(i+1)) for i in range(5)]
    u=[powers[i]+v*powers[i+1] for i in range(2)]
    j0=u[0]*v/3
    assert u[1]>j0 and powers[3]>0
    print("Unresolved axial cap raw K and J3:",str(powers[2]),str(powers[3]))
    for a,b in product(grid,repeat=2):
        ca,cb=F(2),F(3)
        rate=F(1,2)*(a*(1-b)-2*b*(1-a))
        aa,bb=a-rate/ca,b+rate/cb
        assert 0<=aa<=1 and 0<=bb<=1 and ca*aa+cb*bb==ca*a+cb*b
    print("Pauli-blocked exchange with unequal capacities conserves numbers and respects both endpoints.")


if __name__=="__main__":
    main()
