"""Tim phuong phap manh hon, van dung giao thuc HE (thong ke cong duoc, tru duoc).
GLS: moi phong tu 'lam trang' du lieu bang V_k = s0*11' + s1*RBF + s2*I truoc khi gui Z'V^-1Z, Z'V^-1t; phong moi du doan bang BLUP cung V.
Moi sieu tham so chon bang kiem tra cheo TRONG tap nguon huan luyen. DS=<bo> python better.py <seed..>|sum"""
import sys,itertools,glob
ARG=sys.argv[1:];s_=open('final.py').read().split("mode=sys.argv[1]")[0];exec(s_)
from mask import labstat
OB=OUT+'_better';U=np.column_stack([np.clip((X[:,j]-PUB[k][0])/(PUB[k][1]-PUB[k][0]),0,1) for j,k in enumerate(names)])
def fmap(nm):
    if nm=='spline': return Z
    if nm=='spline+tuongtac':
        i=[a for a in range(U.shape[1])];P=[U[:,[a]]*U[:,[b]] for a in i for b in i if a<b];return np.c_[Z,np.hstack(P)]
    g=np.random.RandomState(1);m=120;W=g.normal(size=(U.shape[1],m))/.5;R=np.sqrt(2/m)*np.cos(U@W+g.uniform(0,2*np.pi,m))*3;return np.c_[Z,R] if nm=='spline+RFF' else np.c_[np.ones(len(U)),R]
FM={a:fmap(a) for a in('spline','spline+tuongtac')}
ia=names.index('logage') if 'logage' in names else None;UC=np.delete(U,ia,1) if ia is not None else U;UA=U[:,ia] if ia is not None else np.zeros(len(U))
def Kf(a,b,th): s0,s1,l,_,la=th;return s0+s1*np.exp(-((UC[a][:,None]-UC[b][None])**2).sum(2)/(2*l*l)-(UA[a][:,None]-UA[b][None])**2/(2*la*la))
def gls(F,L,th):   # thong ke cong duoc cua tung phong
    o={}
    for k,i in L.items(): V=Kf(i,i,th)+th[3]*np.eye(len(i));S=np.linalg.solve(V,np.c_[F[i],t[i]]);G=F[i].T@S;o[k]=(G[:,:-1],G[:,-1])
    return o
def sol(St,lam): A=sum(x[0] for x in St);b=sum(x[1] for x in St);R=lam*np.eye(len(b));R[0,0]=1e-6;return np.linalg.solve(A+R,b)
def blup(F,w,c,tt,th): return F[tt]@w+Kf(tt,c,th)@np.linalg.solve(Kf(c,c,th)+th[3]*np.eye(len(c)),t[c]-F[c]@w)
def tasks(tr,seed):    # nhiem vu gia lap tu nguon huan luyen
    T=[]
    for k in np.unique(src[tr]):
        i=tr[src[tr]==k];um=np.random.RandomState(seed+k).permutation(np.unique(mix[i]))
        if len(um)>=MINM: T.append((k,{q:i[np.isin(mix[i],um[:q])] for q in KS},i[~np.isin(mix[i],um[:KM])]))
    return T
def score(f,T):
    a=n_=0
    for k,C,tt in T:
        for q in KS: a+=((ex(f(C[q],tt))-y[tt])**2).sum();n_+=len(tt)
    return a/n_
TH=[x for x in itertools.product((.01,.03,.1),(.01,.03,.1),(.12,.25,.5),(.003,.01),(.3,.8)) if ia is not None or x[4]==.3];TH=[TH[i] for i in np.random.RandomState(3).permutation(len(TH))[:54]]
if ARG[0]=='ref':    # doi chung dung du lieu THO + cung buoc BLUP
    from xgboost import XGBRegressor
    G=[dict(max_depth=a,learning_rate=b,n_estimators=c,min_child_weight=m,reg_lambda=l) for a,b,c,m,l in((3,.08,500,3,1),(4,.05,600,5,5),(5,.05,500,3,5),(6,.05,400,5,10),(6,.06,400,1,1),(8,.04,400,10,10))];mk=lambda g:XGBRegressor(**g,subsample=.8,colsample_bytree=.8,n_jobs=1)
    from scipy.linalg import cho_factor,solve_triangular
    for s in map(int,ARG[1:]):
        R=[];CH=pickle.load(open(f'{OB}/{s}.pkl','rb'))[1]
        for f,(tr,te,T) in enumerate(folds(s)):
            th=CH[f][0];a,b=next(GroupKFold(4,shuffle=True,random_state=1).split(tr,groups=src[tr]));Ti=tasks(tr[b],77);M={}
            bl=lambda l:lambda c,tt:l[tt]+Kf(tt,c,th)@np.linalg.solve(Kf(c,c,th)+th[3]*np.eye(len(c)),t[c]-l[c])
            g=min(G,key=lambda g:score(bl(mk(g).fit(X[tr[a]],t[tr[a]]).predict(X)),Ti))   # tune dung tieu chi cuoi cung
            M['XGB tho tune + BLUP']=bl(mk(g).fit(X[tr],t[tr]).predict(X));o=np.zeros(len(tr));Lk=[np.where(src[tr]==k)[0] for k in np.unique(src[tr])]
            for _ in range(3):
                l=mk(g).fit(X[tr],t[tr]-o).predict(X)
                for i in Lk: K_=Kf(tr[i],tr[i],th);o[i]=K_@np.linalg.solve(K_+th[3]*np.eye(len(i)),t[tr[i]]-l[tr[i]])
            M['XGB tho + hieu ung phong GP + BLUP']=bl(l)
            if s<int(os.environ.get('GPS','3')):
                lam=CH[f][1]['spline'][1];pr=np.r_[25.,np.full(Z.shape[1]-1,1/lam)]
                def Kg(i,j): n2=((U[i]**2).sum(1)[:,None]+(U[j]**2).sum(1)[None]-2*U[i]@U[j].T).clip(0);return (Z[i]*pr)@Z[j].T+.05*np.exp(-n2/(2*.3**2))
                V=Kg(tr,tr)
                for i in Lk: V[np.ix_(i,i)]+=Kf(tr[i],tr[i],th)
                V[np.diag_indices(len(V))]+=th[3];Lc=np.linalg.cholesky(V);del V;m0=t[tr].mean();al=solve_triangular(Lc,t[tr]-m0,lower=True);B_=solve_triangular(Lc,Kg(tr,te),lower=True);ix={v:u for u,v in enumerate(te)};mu=np.zeros(len(y));mu[te]=m0+B_.T@al
                def gp(c,tt): a_=[ix[v] for v in c];b_=[ix[v] for v in tt];Kc=Kg(c,c)-B_[:,a_].T@B_[:,a_]+Kf(c,c,th)+th[3]*np.eye(len(c));return mu[tt]+(Kg(tt,c)-B_[:,b_].T@B_[:,a_]+Kf(tt,c,th))@np.linalg.solve(Kc,t[c]-mu[c])
                M['GP gop du lieu tho (moc tran)']=gp
            for k,C,tt in T:
                for q in KS:
                    for nm,g_ in M.items(): v=ex(g_(C[q],tt))-y[tt];R.append((s,k,q,nm,(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,[]),open(f'{OB}/ref_{s}.pkl','wb'))
elif ARG[0]!='sum':
    os.makedirs(OB,exist_ok=True)
    for s in map(int,ARG):
        R=[];CH=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            Ls={k:tr[src[tr]==k] for k in np.unique(src[tr])};inn=[]
            for a,b in GroupKFold(3,shuffle=True,random_state=5).split(tr,groups=src[tr]):
                ka=set(src[tr[a]]);inn.append(({k:v for k,v in Ls.items() if k in ka},tasks(tr[b],77)))
            def cv(fm,th,lams):
                F=FM[fm];q=np.zeros(len(lams))
                for L,Ti in inn:
                    St=list(gls(F,L,th).values())
                    for j,l in enumerate(lams): w=sol(St,l);q[j]+=score(lambda c,tt:blup(F,w,c,tt,th),Ti)
                return q/3
            r=[(cv('spline',th,(1.,))[0],th) for th in TH];th=min(r)[1];M={}
            lam=(.1,.3,1.,3.,10.,30.);best={fm:(lambda q:(q.min(),lam[q.argmin()]))(cv(fm,th,lam)) for fm in FM}
            old={k:labstat(Z[i],t[i]) for k,i in Ls.items()};A=sum(x[0] for x in old.values());b=sum(x[1] for x in old.values());zb=sum(x[2] for x in old.values());tb=sum(x[3] for x in old.values())
            w=np.linalg.solve(A+np.eye(p-1),b);wo=np.r_[(tb-zb@w)/len(old),w];M['ban hien tai']=lambda c,tt:person(wo,c,tt)
            M['hien tai + BLUP o phong moi']=lambda c,tt:blup(Z,wo,c,tt,th)
            for fm in FM: M['GLS '+fm]=(lambda F,w:lambda c,tt:blup(F,w,c,tt,th))(FM[fm],sol(gls(FM[fm],Ls,th).values(),best[fm][1]))
            fb=min(best,key=lambda a:best[a][0]);M['GLS tu chon']=M['GLS '+fb];CH.append((th,best,fb))
            M['chi BLUP tai cho (khong chia se)']=lambda c,tt:blup(np.ones((len(y),1)),np.array([t[tr].mean()]),c,tt,th)
            for k,C,tt in T:
                for q in KS:
                    for nm,g in M.items(): v=ex(g(C[q],tt))-y[tt];R.append((s,k,q,nm,(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,CH),open(f'{OB}/{s}.pkl','wb'))
else:
    A=[pickle.load(open(f,'rb')) for f in glob.glob(OB+'/*.pkl')];D=pd.DataFrame([x for a in A for x in a[0]],columns='s k q m sse b n'.split());print('==',DS,len(A),'file');ref=os.environ.get('REF','ban hien tai')
    for m in D.m.unique():
        o=[]
        for q in KS:
            g=lambda a:D[(D.m==a)&(D.q==q)].groupby('k')[['sse','n']].sum().values
            ss=D[D.m==m].s.unique();h_=D[D.s.isin(ss)&(D.m==ref)&(D.q==q)].groupby('k')[['sse','n']].sum().values;u,v=g(m),h_;z=np.random.RandomState(0);B=[]
            for _ in range(1000): i=z.randint(len(u),size=len(u));B.append(np.sqrt(u[i,0].sum()/u[i,1].sum())-np.sqrt(v[i,0].sum()/v[i,1].sum()))
            o.append('k=%d %.2f [%+.2f..%+.2f]'%(q,np.sqrt(u[:,0].sum()/u[:,1].sum()),*np.percentile(B,[2.5,97.5])))
        print('%-34s'%m,' | '.join(o))
    from collections import Counter
    print('theta:',Counter(c[0] for a in A for c in a[1]).most_common(3),'| chon:',Counter(c[2] for a in A for c in a[1]),'| lam:',{f:Counter(c[1][f][1] for a in A for c in a[1]).most_common(2) for f in FM})
