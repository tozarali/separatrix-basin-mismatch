import sys, time, numpy as np, json
import os; sys.path.insert(0,os.environ.get('PKG','..'))
from basin_trace import Model, ref_separatrices
from theory.leading_order import modified_terms
dt=0.002
Rs=np.linspace(0.05,2.0,79)
out={}
for c in [0.05,0.15,0.30,0.60]:
    t0=time.time(); M=Model(c,0.0)
    br=[]
    for P in ref_separatrices(M, Rs.max(), dt=dt):
        x,v=P[1:].T; F,a,b=modified_terms(M,x,v); fx,fv=F.T
        fa=fx*a[:,1]-fv*a[:,0]; fb=fx*b[:,1]-fv*b[:,0]
        g=np.exp(c*dt); IA=np.zeros_like(fa); IB=np.zeros_like(fb)
        incA=dt/2*(g*fa[:-1]+fa[1:]); incB=dt/2*(g*fb[:-1]+fb[1:])
        # recursion I[i]=g*I[i-1]+inc  -> closed form via cumulative with scaling
        k=np.arange(1,len(fa)); w=g**(-k.astype(float))
        # avoid overflow: g^k for k up to 6e5 * c*dt ... use log-domain chunks
        for arr,inc in ((IA,incA),(IB,incB)):
            acc=0.0
            for i in range(1,len(arr)): acc=g*acc+inc[i-1]; arr[i]=acc
        br.append((x,v,IA,IB))
    s=np.sqrt(c*c+4); ths=(2*s-c)/(2*s+c)
    res=[]
    for R in Rs:
        A=[];B=[];first=0;tot=0
        for x,v,IA,IB in br:
            ins=(np.abs(x)<=R)&(np.abs(v)<=R)
            A.append(IA[ins]);B.append(IB[ins])
            edges=np.flatnonzero(np.diff(np.r_[False,ins,False]))
            # share of K at theta=1 from first visit
            strip=np.abs(IA+IB)
            vis=[strip[s0:s1].sum() for s0,s1 in zip(edges[::2],edges[1::2])]
            first+=vis[0] if vis else 0; tot+=sum(vis)
        A=np.concatenate(A);B=np.concatenate(B); m=B!=0
        r=-A[m]/B[m]; o=r.argsort(); r=r[o]; cw=np.cumsum(np.abs(B[m][o])); half=cw[-1]/2
        lo=r[np.searchsorted(cw,half,'left')]; hi=r[np.searchsorted(cw,half,'right')]
        K=lambda th: dt/(2*R)**2*np.abs(A+th*B).sum()
        res.append(dict(R=float(R),lo=float(lo),hi=float(hi),first_share=float(first/tot),K0=K(0.0),K1=K(1.0),Kopt=K(np.clip(lo,0,1))))
    out[c]=dict(theta_star=float(ths),rows=res)
    print(c, ths, time.time()-t0, [(round(r['R'],2),round(r['lo'],3),round(r['first_share'],3)) for r in res[::3]], flush=True)
import os; json.dump(out,open(os.environ.get('OUT','smallbox.json'),'w'))
