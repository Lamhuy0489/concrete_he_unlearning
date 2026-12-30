import numpy as np,pandas as pd
S=['slag','fly_ash','silica_fume','limestone','calcined_clay','other_scm']
PUB=dict(wb=(.15,1.2),B=(100,900),slag=(0,.9),fly_ash=(0,.8),silica_fume=(0,.25),limestone=(0,.6),calcined_clay=(0,.5),other_scm=(0,.4),sp_r=(0,.03),sand_r=(.25,.7),logage=(0,np.log(365)))
def load(n):
    d=pd.read_csv(f'{n}.csv');B=d.cement+d[S].sum(axis=1);e=pd.DataFrame(dict(wb=d.water/B,B=B))
    for s in S: e[s]=d[s]/B
    if n!='plants': e['sp_r']=d.sp/B;e['sand_r']=d.fine_agg/(d.fine_agg+d.coarse_agg)
    if d.age_d.nunique()>1: e['logage']=np.log(d.age_d.clip(1))
    e=e.loc[:,e.nunique()>1];return d,e
def basis(X,names):
    U=np.column_stack([np.clip((X[:,j]-PUB[k][0])/(PUB[k][1]-PUB[k][0]),0,1) for j,k in enumerate(names)]);a=U[:,[names.index('logage')]] if 'logage' in names else None
    B=[np.ones((len(X),1))];G=[-1]
    for j,k in enumerate(names):
        u=U[:,[j]];kn=(.15,.3,.5,.7) if k in('wb','B','logage') else (.15,.4)
        h=np.hstack([u]+[np.maximum(u-t,0) for t in kn])
        if a is not None and k!='logage': h=np.hstack([h,h*a,h*a*a])
        B.append(h);G+=[j]*h.shape[1]
    return np.hstack(B),np.array(G)
class Stat:
    def __init__(s,p): s.p=p;s.iu=np.triu_indices(p);s.k=len(s.iu[0]);s.L=s.k+p+2
    def make(s,Z,t): return np.r_[(Z.T@Z)[s.iu],Z.T@t,t@t,len(t)]
    # hieu chinh y'=y*exp(d): b-=d*A[:,0]; yy-=2d*sum(t')-d^2*n  (tuyen tinh theo thong ke)
    def aux(s,v): x=np.zeros((2,s.L));x[0,s.k:s.k+s.p]=v[:s.p];x[0,s.k+s.p]=2*v[s.k];x[1,s.k+s.p]=v[-1];return x
    def solve(s,v,lams=np.logspace(-2,2.5,10)):
        p=s.p;A=np.zeros((p,p));A[s.iu]=v[:s.k];A=A+A.T-np.diag(np.diag(A));b=v[s.k:s.k+p];yy,n=v[-2:];best=(np.inf,None)
        for l in lams:
            R=l*np.eye(p);R[0,0]=1e-6;M=np.linalg.solve(A+R,np.c_[b,A]);w=M[:,0];df=np.trace(M[:,1:]);r=max(yy-2*w@b+w@A@w,1e-9);g=r/n/(1-min(df/n,.99))**2
            if g<best[0]: best=(g,w)
        return best[1]
