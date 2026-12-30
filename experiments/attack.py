"""Ben giu khoa to mo: xoa tung nguon that, thu khoi phuc thong tin cua no. R2=1: lo hoan toan; R2<=0: khong hon doan bua."""
import sys,warnings,numpy as np
warnings.filterwarnings('ignore')
from core import *
from mask import labstat
from sklearn.model_selection import KFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
n=sys.argv[1];d,e=load(n);Z,_=basis(e.values,list(e.columns));t=np.log(d.fc_MPa.values);src=d.src.astype('category').cat.codes.values.astype(int);K=src.max()+1;q=Z.shape[1]-1
P=[labstat(Z[src==k],t[src==k]) for k in range(K)];A=sum(x[0] for x in P);b=sum(x[1] for x in P);zs=sum(x[2] for x in P);ts_=sum(x[3] for x in P);I=np.eye(q)
c=[x for x in('slag','fly_ash','silica_fume','limestone','calcined_clay','other_scm') if x in e];B=e.wb.values;Tg={'N/CKD':np.array([B[src==k].mean() for k in range(K)]),'tong CKD':np.array([e.B.values[src==k].mean() for k in range(K)]),'ty le phu gia':np.array([e[c].sum(axis=1).values[src==k].mean() for k in range(K)]),'cuong do':np.array([d.fc_MPa.values[src==k].mean() for k in range(K)])}
r2=lambda p,y:1-((p-y)**2).sum()/((y-y.mean())**2).sum();rng=np.random.RandomState(0)
print('==',n,K,'nguon')
def show(l,v): print('%-48s'%l,' '.join('%s %.2f'%(a,x) for a,x in v.items()))
show('giai ma tong (ban cu), xoa tung nguon',{a:1. for a in Tg})
for m in(3,5,10,20):
    v={a:[] for a in Tg}
    for _ in range(20):
        g=rng.permutation(K)[:K//m*m].reshape(-1,m)
        for a,y in Tg.items(): v[a].append(r2(np.repeat(y[g].mean(1),m),y[g].ravel()))
    show(f'giai ma tong, moi lan xoa {m} nguon cung luc',{a:np.mean(x) for a,x in v.items()})
for cc in(.3,1.):
    show(f'giai ma tong + nhieu {cc}',{a:np.mean([r2(y.mean()+(y-y.mean()+rng.normal(size=K)*np.sqrt(2)*cc*np.sqrt((y**2).mean()))*y.var()/(y.var()+2*cc**2*(y**2).mean()),y) for _ in range(20)]) for a,y in Tg.items()})
w1=np.linalg.solve(A+I,b);i1=(ts_-zs@w1)/K;F=[]
for k in range(K):
    w2=np.linalg.solve(A-P[k][0]+I,b-P[k][1]);i2=(ts_-P[k][3]-(zs-P[k][2])@w2)/(K-1);dw=w1-w2;g=(A+I)@dw;nr=np.linalg.norm(dw)+1e-12;ng=np.linalg.norm(g)+1e-12;F.append(np.r_[i1-i2,np.log(nr),np.log(ng),dw/nr,g/ng])   # g: ke tan cong duoc CHO BIET ca A that
F=np.array(F);cv=KFold(5,shuffle=True,random_state=0);v={}
for a,y in Tg.items():
    Yh=[cross_val_predict(m,F,y,cv=cv) for m in(make_pipeline(QuantileTransformer(n_quantiles=50,output_distribution='normal'),RidgeCV(np.logspace(0,5,11))),RandomForestRegressor(300,max_features=.3,min_samples_leaf=3,random_state=0,n_jobs=1))];v[a]=max(r2(p,y) for p in Yh)
    if a=='N/CKD': one=np.array([np.allclose(P[k][0],0,atol=1e-9) for k in range(K)])
show('CHE: tu chenh lech mo hinh, ke tan cong manh',v);print('   (duoc biet A that + 80%% nguon khac de luyen; lay cach tot nhat trong 2). Nguon khong co phuong sai noi bo -> dw=0: %d'%one.sum())
# tan cong 2: tu ma tran da che Y=R[A+I|b], uoc luong [A+I|b]^T[A+I|b] roi tru
Bf=np.c_[A+I,b];pick=[k for k in np.argsort([-np.trace(x[0]) for x in P])][:3]+list(rng.choice(np.where(~one)[0],3,replace=False))
def est(M,m):
    G=0
    for _ in range(m): Y=rng.normal(size=(q,q))@M;G=G+Y.T@Y
    G=G[:q,:q]/(q*m);l,U=np.linalg.eigh(G);return (U*np.sqrt(l.clip(0)))@U.T
cos=lambda x,y:(x*y).sum()/np.linalg.norm(x)/np.linalg.norm(y)
for m in(1,10,100): 
    a1=est(Bf,m);r=[]
    for k in pick: a2=est(np.c_[A-P[k][0]+I,b-P[k][1]],m);r.append(abs(cos(a1-a2,P[k][0])))
    print('CHE: tan cong ma tran da che, %3d lan cong bo truoc va sau: do giong (cos) voi thong ke that: 3 nguon lon nhat %s | 3 nguon ngau nhien %s'%(m,np.round(r[:3],2),np.round(r[3:],2)))
