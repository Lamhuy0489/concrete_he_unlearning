"""Kiem toan truoc khi viet bao. DS=<bo> python kiem_toan.py goc|cum|rong <seed..>
goc: tu chay lai ban ro cua ban chot; cum: gop cac nguon co cap phoi chung vao cung 1 nhom chia (chong ro ri train-test); rong: 54 bo theta x 5 lam, khong rut gon"""
import sys,os,pickle
MD=sys.argv[1];SD=list(map(int,sys.argv[2:]))
sys.argv=[sys.argv[0],'none'];exec(open('gls_he.py').read().split("if ARG[0] in('ro','he')")[0])
KM=max(KS);cl=src.copy()
if MD=='cum':
    dd=d.fillna(0);C=[c for c in dd if c not in('src','mix','fc_MPa')];key=dd[C].round(0).apply(tuple,axis=1);par=list(range(src.max()+1))
    def fd(a):
        while par[a]!=a: a=par[a]
        return a
    for _,i in dd.groupby(key).groups.items():
        u=np.unique(src[np.asarray(i)])
        for v in u[1:]: par[fd(v)]=fd(u[0])
    cl=np.array([fd(a) for a in src]);print(DS,'nguon',src.max()+1,'-> cum',len(np.unique(cl)))
def sel_(tr,seed,CD):
    g=np.random.RandomState(seed);best=(9e9,);Ls={k:tr[src[tr]==k] for k in np.unique(src[tr])};sp=[(set(src[tr[a]]),tasks(tr[b],55)) for a,b in GroupKFold(3,shuffle=True,random_state=9).split(tr,groups=cl[tr])]
    for c in CD:
        Q=gls(Z,Ls,c);r=np.zeros(len(LAMS))
        for ka,Ti in sp:
            St=[Q[k] for k in Ls if k in ka];A=sum(x[0] for x in St);b=sum(x[1] for x in St);w0=sol(St,10.);eta=g.normal(size=p)*np.sqrt(np.mean([(v-B@w0)**2 for B,v in St],0))*CN
            for j,l in enumerate(LAMS): w=np.linalg.solve(A+np.diag(np.r_[1e-6,np.full(p-1,l)]),b+eta);r[j]+=score(lambda c_,tt:blup(Z,w,c_,tt,c),Ti)
        if r.min()<best[0]: best=(r.min(),c,LAMS[r.argmin()])
    return best[1:]
CD=TH+CAND if MD=='rong' else CAND
os.makedirs('out_kt',exist_ok=True)
for s in SD:
    O=[];SE=[]
    for f,(tr,te) in enumerate(GroupKFold(5,shuffle=True,random_state=s).split(X,y,cl)):
        T=[]
        for k in np.unique(src[te]):
            i=te[src[te]==k];um=np.random.RandomState(100000*s+int(k)).permutation(np.unique(mix[i]))
            if len(um)>=MINM: T.append((k,{q:i[np.isin(mix[i],um[:q])] for q in KS},i[~np.isin(mix[i],um[:KM])]))
        se=sel_(tr,60+10*s+f,CD);setp(*se);SE.append(se);ks=np.unique(src[tr]);P=[st_(X[tr[src[tr]==k]],t[tr[src[tr]==k]]) for k in ks];TT=add(P);w=so(TT);sg=np.sqrt(np.mean([(b-A@w)**2 for A,b in P],0));w=so(TT,np.random.RandomState(4000+10*s+f).normal(size=p)*sg*CN)
        M={'moi':lambda c,tt:blup(Z,w,c,tt,th),'abrams':abrams}
        if MD=='cum':
            from xgboost import XGBRegressor
            l=XGBRegressor(max_depth=4,learning_rate=.05,n_estimators=600,min_child_weight=5,reg_lambda=5,subsample=.8,colsample_bytree=.8,n_jobs=1);o=np.zeros(len(tr));Lk=[np.where(src[tr]==k)[0] for k in ks]
            for _ in range(3):
                q_=l.fit(X[tr],t[tr]-o).predict(X)
                for i in Lk: K_=Kf(tr[i],tr[i],th);o[i]=K_@np.linalg.solve(K_+th[3]*np.eye(len(i)),t[tr[i]]-q_[tr[i]])
            M['xgb']=lambda c,tt:q_[tt]+Kf(tt,c,th)@np.linalg.solve(Kf(c,c,th)+th[3]*np.eye(len(c)),t[c]-q_[c])
        for k,C_,tt in T:
            for q in KS:
                for nm,g in M.items(): O.append((s,k,q,nm,tt,ex(g(C_[q],tt))))
    pickle.dump((O,SE),open(f'out_kt/{DS}_{MD}_{s}.pkl','wb'))
