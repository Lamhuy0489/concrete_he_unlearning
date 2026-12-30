"""BAN MOI: GLS + BLUP qua CKKS, che + nhieu; theta (4 ung vien cong khai) va lam (5 muc) chon bang KIEM TRA CHEO LIEN PHONG:
may chu tru tam 1/3 so phong tren ban ma, cong bo mo hinh co che + nhieu, nhom bi tru tu cham sai so tai cho va gui tong sai so ma hoa.
DS=<bo> python gls_he.py ro|he <seed..> ; sum ; attack <c..>"""
import sys,json,secrets,glob,os
ARG=sys.argv[1:];CN=float(os.environ.get('CN','2')) if 'os' in globals() else 2.;sys.argv=[sys.argv[0],'none'];exec(open('better.py').read().split("if ARG[0]=='ref'")[0].replace("ARG=sys.argv[1:];",""))
from mask import HE
SC=[a for a in S if a in names];age=d.age_d.values;LON=os.environ.get('LON')=='1';OG=OUT+('_glslon' if LON else '_gls')
CAND=[(.03,a,b,.01,.5) for a in(.01,.1) for b in(.25,.5)];LAMS=(1.,3.,10.,30.,100.)
def setp(t_,l): global th,LA,lv;th=t_;LA=l;lv=np.r_[1e-6,np.full(p-1,l)]
def select(tr,seed):
    g=np.random.RandomState(seed);best=(9e9,)
    Ls={k:tr[src[tr]==k] for k in np.unique(src[tr])};sp=[(set(src[tr[a]]),tasks(tr[b],55)) for a,b in GroupKFold(3,shuffle=True,random_state=9).split(tr,groups=src[tr])]
    for c in CAND:
        Q=gls(Z,Ls,c);r=np.zeros(len(LAMS))
        for ka,Ti in sp:
            St=[Q[k] for k in Ls if k in ka];A=sum(x[0] for x in St);b=sum(x[1] for x in St);w0=sol(St,10.);eta=g.normal(size=p)*np.sqrt(np.mean([(v-B@w0)**2 for B,v in St],0))*CN
            for j,l in enumerate(LAMS): w=np.linalg.solve(A+np.diag(np.r_[1e-6,np.full(p-1,l)]),b+eta);r[j]+=score(lambda c_,tt:blup(Z,w,c_,tt,c),Ti)
        if r.min()<best[0]: best=(r.min(),c,LAMS[r.argmin()])
    return best[1:]
def ker(Ua,la): C=np.delete(Ua,ia,1) if ia is not None else Ua;a=Ua[:,ia] if ia is not None else np.zeros(len(Ua));return th[0]+th[1]*np.exp(-((C[:,None]-C[None])**2).sum(2)/(2*th[2]**2)-(a[:,None]-a[None])**2/(2*th[4]**2))
def st_(Xi,ti): B,_=basis(Xi,names);u_=np.column_stack([np.clip((Xi[:,j]-PUB[k][0])/(PUB[k][1]-PUB[k][0]),0,1) for j,k in enumerate(names)]);G=B.T@np.linalg.solve(ker(u_,0)+th[3]*np.eye(len(ti)),np.c_[B,ti]);return G[:,:-1],G[:,-1]
def cheat(kind,i,r):
    yy=y[i].copy();Xi=X[i].copy()
    if kind=='bia so': yy=r.normal(45,5,len(i)).clip(5)
    elif kind=='chep ket qua':
        for a in np.unique(age[i]): m=age[i]==a;yy[m]=r.choice(y[i][m])*r.normal(1,.02,m.sum()).clip(.9,1.1)
    elif kind=='sua mau khong dat':
        m=age[i]>=28
        if m.any(): g=np.median(yy[m]);l=m&(yy<g);yy[l]=g*r.uniform(1,1.05,l.sum())
    elif kind=='nang deu 30%': yy=yy*1.3
    elif kind=='khai bot nuoc 15%': Xi[:,names.index('wb')]*=.85
    elif kind=='giau phu gia': Xi[:,[names.index(a) for a in SC]]=0.
    return st_(Xi,np.log(yy))
KD=['bia so','chep ket qua','sua mau khong dat','nang deu 30%','khai bot nuoc 15%','giau phu gia']
add=lambda L:[sum(x) for x in zip(*L)];so=lambda Q,eta=0.:np.linalg.solve(Q[0]+np.diag(lv),Q[1]+eta)
if ARG[0] in('ro','he'):
    HEM=ARG[0]=='he';os.makedirs(OG,exist_ok=True)
    for s in map(int,ARG[1:]):
        R=[];mx=[];tm=[];SE=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            sel=select(tr,60+10*s+f);setp(*sel);SE.append(sel);ks=np.unique(src[tr]);I={k:tr[src[tr]==k] for k in ks};P={k:st_(X[I[k]],t[I[k]]) for k in ks};TT=add(P.values());w_=so(TT);sg=np.sqrt(np.mean([(b-A@w_)**2 for A,b in P.values()],0));r=np.random.RandomState(4000+10*s+f)
            if HEM:
                h=HE(p);sr=np.random.default_rng(secrets.randbits(128));z0=np.zeros(p);en=lambda x:h.enc(x[0],x[1],z0,0.);a=time.perf_counter();E={k:en(P[k]) for k in ks};t1=(time.perf_counter()-a)/len(ks);S0=None
                for x in E.values(): S0=x if S0 is None else h.lin(S0,x)
                def rel(C,Q): eta=r.normal(size=p)*sg*CN;a=time.perf_counter();w,_=h.open_w(h.mask(C,h.newR(sr),lv,eta));tm.append((t1*1e3,time.perf_counter()-a,h.nc));mx.append(np.abs(ex(Z[te]@w)-ex(Z[te]@so(Q,eta))).max());return w
            else: S0=None;rel=lambda C,Q:so(Q,r.normal(size=p)*sg*CN)
            W={('sach','-','truoc'):rel(S0,TT)}
            if not HEM: W['sach, khong nhieu','-','truoc']=w_
            big=sorted(ks,key=lambda k:-np.trace(P[k][0]))
            for nm,bad in(([('10% lon nhat',np.array(big[:int(.1*len(ks))]))] if LON else [('30%',r.choice(ks,int(.3*len(ks)),replace=False))]) if HEM else [('30%',r.choice(ks,int(.3*len(ks)),replace=False)),('10% lon nhat',np.array(big[:int(.1*len(ks))]))]):
                b=set(bad);good=add([P[k] for k in ks if k not in b])
                for kd in KD[:2] if HEM else KD:
                    if kd=='giau phu gia' and not SC: continue
                    F={k:cheat(kd,I[k],r) for k in bad};C1=C2=None
                    if HEM:
                        C1=S0;ef={k:en(F[k]) for k in bad}
                        for k in bad: C1=h.lin(h.lin(C1,E[k],True),ef[k])
                        C2=C1
                        for k in bad: C2=h.lin(C2,ef[k],True)
                    W[kd,nm,'truoc']=rel(C1,add([good]+list(F.values())));W[kd,nm,'xoa']=rel(C2,good)
            for k,C,tt in T:
                for u in KS:
                    for key,w in W.items(): v=ex(blup(Z,w,C[u],tt,th))-y[tt];R.append((s,k,u,'|'.join(key),(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,mx,tm,SE),open(f'{OG}/{ARG[0]}_{s}.pkl','wb'))
elif ARG[0]=='attack':
    from sklearn.model_selection import KFold;from sklearn.pipeline import make_pipeline;from sklearn.preprocessing import QuantileTransformer;from sklearn.linear_model import RidgeCV;from sklearn.ensemble import RandomForestRegressor
    setp(*select(np.arange(len(y)),1));print(DS,'chon',th,LA);K=src.max()+1;L=[np.where(src==k)[0] for k in range(K)];P=[st_(X[i],t[i]) for i in L];TT=add(P);M0=TT[0]+np.diag(lv);w0=so(TT);sg=np.sqrt(np.mean([(b-A@w0)**2 for A,b in P],0))+1e-9;rng=np.random.RandomState(int(os.environ.get("RS","0")));c_=[names.index(a) for a in SC]
    Yt=np.array([[X[i][:,names.index('wb')].mean(),X[i][:,names.index('B')].mean(),X[i][:,c_].sum(1).mean(),y[i].mean()] for i in L]);big=np.argsort([-np.abs((b-A@w0)/sg).mean() for A,b in P])[:K//5]
    def rl(M,b,c): return np.linalg.solve(M,b+rng.normal(size=p)*sg*c),((rng.normal(size=(p,p))@M)**2).mean(0)
    def ft(k,c): w1,g1=rl(M0,TT[1],c);w2,g2=rl(M0-P[k][0],TT[1]-P[k][1],c);dw=w1-w2;g=M0@dw;a,b=np.linalg.norm(dw)+1e-12,np.linalg.norm(g)+1e-12;return np.r_[np.log(a),np.log(b),dw/a,g/b,g/sg,(g1-g2)/(g1+1e-12)]
    r2=lambda q,v:1-((q-v)**2).sum()/((v-v.mean())**2).sum()
    for c in map(float,ARG[1:]):
        o={0:[],1:[]}
        for a,b in KFold(5,shuffle=True,random_state=0).split(range(K)):
            A1=[(k,ft(k,c)) for k in a for _ in range(3)];A2=[(k,ft(k,c)) for k in b for _ in range(3)]
            for j,m in enumerate((make_pipeline(QuantileTransformer(n_quantiles=50,output_distribution='normal'),RidgeCV(np.logspace(0,5,11))),RandomForestRegressor(150,max_features=.3,min_samples_leaf=3,random_state=0))): q=m.fit(np.array([x for _,x in A1]),Yt[[k for k,_ in A1]]).predict(np.array([x for _,x in A2]));o[j]+=[(k,*v) for (k,_),v in zip(A2,q)]
        O=[np.array(v) for v in o.values()];f=lambda z:' '.join('%.2f'%max(r2(v[z(v),1+j],Yt[v[z(v),0].astype(int),j]) for v in O) for j in range(4));print(DS,'GLS tan cong, nhieu c=%.1f | R2 (N/CKD, CKD, phu gia, cuong do): %s || 20%% nguon anh huong nhat: %s'%(c,f(lambda v:np.ones(len(v),bool)),f(lambda v:np.isin(v[:,0],big))),flush=True)
else:
    D=[]
    for f in glob.glob(OG+'/*.pkl'): D+=[(os.path.basename(f)[:2],*x) for x in pickle.load(open(f,'rb'))[0]]
    D=pd.DataFrame(D,columns='g s k q m sse b n'.split());H=[pickle.load(open(f,'rb')) for f in glob.glob(OG+'/he_*.pkl')];from collections import Counter;print('==',DS,'chon',Counter(v for x in H for v in x[3]).most_common(3),'| CKKS: chenh max %.1e MPa, ma hoa %.0f ms/phong, cong bo %.2f s, %d ct'%(max(max(x[1]) for x in H),*np.median([z for x in H for z in x[2]],0)))
    X_=D[D.g=='ro']
    for m in [a[:-6] for a in X_.m.unique() if a.endswith('|truoc') and not a.startswith('sach')]:
        q=KS[-2] if DS=='bcc' else KS[-1];a,b=[X_[(X_.m==m+v)&(X_.q==q)].groupby('k')[['sse','n']].sum().values for v in('|truoc','|xoa')];z=np.random.RandomState(0);B=[]
        for _ in range(1000): i=z.randint(len(a),size=len(a));B.append(np.sqrt(a[i,0].sum()/a[i,1].sum())-np.sqrt(b[i,0].sum()/b[i,1].sum()))
        print('   k=%d %-34s truoc %.2f sau xoa %.2f loi ich [%+.2f..%+.2f]'%(q,m,np.sqrt(a[:,0].sum()/a[:,1].sum()),np.sqrt(b[:,0].sum()/b[:,1].sum()),*np.percentile(B,[2.5,97.5])))
    for g in('ro','he'):
        for m in D[D.g==g].m.unique():
            x=D[(D.g==g)&(D.m==m)];z=x.groupby('q')[['sse','n']].sum();print(g,'%d seed'%x.s.nunique(),'%-40s'%m,' '.join('k=%d %.2f'%(a,b) for a,b in np.sqrt(z.sse/z.n).items()))
    O=pd.DataFrame([x for pt in('he','xgb','chot') for f in glob.glob(f'{OUT}/{pt}_*.pkl') for x in pickle.load(open(f,'rb'))[0]]+[x for f in glob.glob(OUT+'_better/ref_*.pkl') for x in pickle.load(open(f,'rb'))[0]],columns='s k q m sse b n'.split());N=D[(D.g=='he')&(D.m=='sach|-|truoc')]
    for m in ['CHOT sach','Abrams','XGB tune + hieu ung phong','XGB tho tune + BLUP','XGB tho + hieu ung phong GP + BLUP','GP gop du lieu tho (moc tran)']:
        o=[]
        for q in KS:
            j=O[(O.m==m)&(O.q==q)].set_index(['s','k']).join(N[N.q==q].set_index(['s','k'])[['sse','n']],rsuffix='_r',how='inner').groupby('k')[['sse','sse_r','n']].sum().values
            if not len(j): continue
            z=np.random.RandomState(0);B=[]
            for _ in range(1000): u=j[z.randint(len(j),size=len(j))].sum(0);B.append(np.sqrt(u[0]/u[2])-np.sqrt(u[1]/u[2]))
            u=j.sum(0);o.append('k=%d %.2f vs %.2f [%+.2f..%+.2f]'%(q,np.sqrt(u[0]/u[2]),np.sqrt(u[1]/u[2]),*np.percentile(B,[2.5,97.5])))
        print('%-37s vs MOI (HE)'%m,' | '.join(o))
