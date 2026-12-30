"""Tan cong hop nhat vao ban CHE: ke tan cong dung chenh lech mo hinh + chenh lech uoc luong tu ma tran da che (1 lan cong bo moi trang thai),
duoc cho biet ca A that va 80% nguon khac de luyen. m = so nguon xoa cung luc, c = muc nhieu may chu cong vao cot b (98 so, khong phai 5051 so)."""
import sys,warnings,numpy as np
warnings.filterwarnings('ignore')
src_=open('attack.py').read();exec(src_.split("print('==',n")[0]);n,KQ=sys.argv[1],[tuple(map(float,a.split(','))) for a in sys.argv[2:]]
M0=A+I;w0=np.linalg.solve(M0,b);G0=np.array([P[k][1]-P[k][0]@w0 for k in range(K)]);sg=np.sqrt((G0**2).mean(0))+1e-9;res=np.array([P[k][3]-P[k][2]@w0 for k in range(K)]);sr_=res.std()
def rel(M,bb,zz,tt,KK,c):   # nhung gi ben giu khoa thay o 1 lan cong bo
    bb=bb+rng.normal(size=q)*sg*c;w=np.linalg.solve(M,bb);i=(tt-zz@w+rng.normal()*sr_*c)/KK;Y=rng.normal(size=(q,q))@M;return w,i,(Y**2).mean(0)
def feat(g,c):
    a=rel(M0,b,zs,ts_,K,c);D=[sum(P[k][j] for k in g) for j in range(4)];z=rel(M0-D[0],b-D[1],zs-D[2],ts_-D[3],K-len(g),c)
    dw=a[0]-z[0];gg=M0@dw;ng=np.linalg.norm(gg)+1e-12;nr=np.linalg.norm(dw)+1e-12;y2=(a[2]-z[2])/a[2];return np.r_[a[1]*K-z[1]*(K-len(g)),np.log(nr),np.log(ng),dw/nr,gg/ng,gg/sg,y2]
def groups(L,m,rep): return [g for _ in range(rep) for g in rng.permutation(L)[:len(L)//m*m].reshape(-1,m)]
names_=list(Tg);Yt=np.array([Tg[a] for a in names_]).T
for m,c in KQ:
    m=int(m);o={a:[[],[]] for a in names_};O={}
    for tr,te in KFold(5,shuffle=True,random_state=0).split(np.arange(K)):
        g1=groups(tr,m,3 if m==1 else 4*m);g2=groups(te,m,1 if m==1 and c==0 else 3) if len(te)>=m else [];X1=np.array([feat(g,c) for g in g1]);X2=np.array([feat(g,c) for g in g2])
        for nm,md in(('r',make_pipeline(QuantileTransformer(n_quantiles=50,output_distribution='normal'),RidgeCV(np.logspace(0,5,11)))),('f',RandomForestRegressor(150,max_features=.3,min_samples_leaf=3,random_state=0))):
            pr=md.fit(X1,np.array([Yt[g].mean(0) for g in g1])).predict(X2)
            for g,x in zip(g2,pr):
                for k in g: O.setdefault(nm,[]).append((k,*x))
    v={};big=np.argsort(-np.abs(G0/sg).mean(1))[:K//5];vb={}
    for j,a in enumerate(names_): v[a]=max(r2(np.array(x)[:,1+j],Yt[np.array(x)[:,0].astype(int),j]) for x in O.values())
    for j,a in enumerate(names_):
        q_=[]
        for x in O.values():
            x=np.array(x);z=np.isin(x[:,0].astype(int),big);q_.append(r2(x[z,1+j],Yt[x[z,0].astype(int),j]))
        vb[a]=max(q_)
    print(n,'CHE | xoa %2d nguon/lan | nhieu c=%.1f | ke tan cong khoi phuc R2:'%(m,c),' '.join('%s %.2f'%(a,x) for a,x in v.items()),'|| 20% nguon anh huong lon nhat:',' '.join('%.2f'%x for x in vb.values()),flush=True)
