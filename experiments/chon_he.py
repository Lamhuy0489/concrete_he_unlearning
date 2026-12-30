"""Buoc chon tham so lien phong chay CKKS THAT: DS=<bo> python chon_he.py <seed> <fold..>. May chu tru tam 1/3 so phong tren ban ma."""
import sys;AR=sys.argv[1:];sys.argv=['x','none'];exec(open('gls_he.py').read().split("if ARG[0] in('ro','he')")[0])
s=int(AR[0]);FS=list(map(int,AR[1:]))
for f,(tr,te,T) in enumerate(folds(s)):
    if f not in FS: continue
    a0=time.perf_counter();g=np.random.RandomState(60+10*s+f);sr=np.random.default_rng(secrets.randbits(128));Ls={k:tr[src[tr]==k] for k in np.unique(src[tr])};sp=[(set(src[tr[a]]),tasks(tr[b],55)) for a,b in GroupKFold(3,shuffle=True,random_state=9).split(tr,groups=src[tr])];best=(9e9,);mx=0;nr=0;h=HE(p)
    for c in CAND:
        Q=gls(Z,Ls,c);E={k:h.enc(Q[k][0],Q[k][1],np.zeros(p),0.) for k in Ls};S=None;r=np.zeros(len(LAMS))
        for x in E.values(): S=x if S is None else h.lin(S,x)
        for ka,Ti in sp:
            C=S
            for k in Ls:
                if k not in ka: C=h.lin(C,E[k],True)
            St=[Q[k] for k in Ls if k in ka];A=sum(x[0] for x in St);b=sum(x[1] for x in St);w0=sol(St,10.);eta=g.normal(size=p)*np.sqrt(np.mean([(v-B@w0)**2 for B,v in St],0))*CN
            for j,l in enumerate(LAMS):
                L=np.r_[1e-6,np.full(p-1,l)];w,_=h.open_w(h.mask(C,h.newR(sr),L,eta));mx=max(mx,np.abs(ex(Z[tr]@w)-ex(Z[tr]@np.linalg.solve(A+np.diag(L),b+eta))).max());nr+=1;r[j]+=score(lambda c_,tt:blup(Z,w,c_,tt,c),Ti)
        if r.min()<best[0]: best=(r.min(),c,LAMS[r.argmin()])
    print(DS,'seed',s,'fold',f,'| HE chon',best[1:],'| ban ro chon',select(tr,60+10*s+f),'| %d lan cong bo, chenh max %.1e MPa, %.0f s'%(nr,mx,time.perf_counter()-a0),flush=True)
