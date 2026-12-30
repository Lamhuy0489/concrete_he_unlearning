"""Thi nghiem chinh tren BCC, tach vai: PHONG (ma hoa bang khoa cong khai) -> MAY CHU (chi co khoa cong khai) -> BEN GIU KHOA (chi thay tong).
python final.py he <seed..>   : toan bo mo hinh duoc uoc luong TU KET QUA GIAI MA CKKS
python final.py xgb <seed..>  : XGBoost gop du lieu tho, tune theo nguon + hieu ung ngau nhien tung phong (doi chung manh)
python final.py sum           : tong hop"""
import sys,os,time,pickle,warnings,numpy as np
warnings.filterwarnings('ignore')
from core import *
from sklearn.model_selection import GroupKFold
DS=os.environ.get('DS','bcc');KM,MINM,LAM=dict(bcc=(5,8,1.),plants=(2,4,1.),unsw=(3,6,.3))[DS];KS=[k for k in(1,2,3,5) if k<=KM];RHO=.3;OUT='out' if DS=='bcc' else 'out_'+DS   # dat truoc, khong chon tren tap kiem tra
d,e=load(DS);names=list(e.columns);X=e.values;y=d.fc_MPa.values;t=np.log(y);src=d.src.astype('category').cat.codes.values.astype(int);mix=d.mix.values;Z,_=basis(X,names);st=Stat(Z.shape[1]);p=st.p
ex=lambda v:np.exp(np.clip(v,0,5.2))
def folds(s):
    for tr,te in GroupKFold(5,shuffle=True,random_state=s).split(X,y,src):
        T=[]
        for k in np.unique(src[te]):
            i=te[src[te]==k];um=np.random.RandomState(100000*s+k).permutation(np.unique(mix[i]))
            if len(um)>=MINM: T.append((k,{q:i[np.isin(mix[i],um[:q])] for q in KS},i[~np.isin(mix[i],um[:KM])]))
        yield tr,te,T
def bu(r,m): u=np.unique(m);return np.mean([r[m==a].mean() for a in u])*len(u)/(len(u)+RHO)
def msg(a,b): return np.r_[st.make(np.c_[np.zeros(len(b)),(a-a.mean(0))[:,1:]],b-b.mean()),a.mean(0),b.mean(),1.]
def fit(v): a=v[:st.L].copy();a[0]=1.;w=st.solve(a);w[0]=0;m=v[st.L:];w[0]=(m[p]-m[:p]@w)/m[p+1];return w
def person(w,c,tt):
    r=t[c]-Z[c]@w;o=bu(r,mix[c]);H=Z[c][:,1:];return Z[tt]@w+o+Z[tt][:,1:]@(H.T@np.linalg.solve(H@H.T+LAM*np.eye(len(c)),r-o))
def person_l(l,c,tt):
    r=t[c]-l[c];o=bu(r,mix[c]);H=Z[c][:,1:];return l[tt]+o+Z[tt][:,1:]@(H.T@np.linalg.solve(H@H.T+LAM*np.eye(len(c)),r-o))
def abrams(c,tt):
    V=[names.index(a) for a in('wb','logage') if a in names];A=lambda i:np.c_[np.ones(len(i)),X[i][:,V]];b0=np.r_[0,-2.5,.25][:len(V)+1];H=A(c);return A(tt)@(b0+np.linalg.solve(H.T@H+np.diag([1e-3,.05,.5][:len(V)+1]),H.T@(t[c]-H@b0)))
mode=sys.argv[1];os.makedirs(OUT,exist_ok=True)
if mode=='he':
    import tenseal as ts
    for s in map(int,sys.argv[2:]):
        R=[];TM=[];MX=0
        for f,(tr,te,T) in enumerate(folds(s)):
            key=ts.context(ts.SCHEME_TYPE.CKKS,8192,coeff_mod_bit_sizes=[60,40,60]);key.global_scale=2**40;pk=key.serialize(save_secret_key=False)
            lab=ts.context_from(pk);srv=ts.context_from(pk);assert not srv.is_private()
            enc=lambda v:[ts.ckks_vector(lab,v[i:i+4096]).serialize() for i in range(0,len(v),4096)]
            ld=lambda B:[ts.ckks_vector_from(srv,b) for b in B]
            dec=lambda C:np.concatenate([ts.ckks_vector_from(key,c.serialize()).decrypt() for c in C])
            ks=np.unique(src[tr]);I={k:tr[src[tr]==k] for k in ks};rng=np.random.RandomState(7000+10*s+f);a=time.perf_counter();P={k:msg(Z[I[k]],t[I[k]]) for k in ks};E={k:enc(P[k]) for k in ks};te_=(time.perf_counter()-a)/len(ks);up=sum(map(len,E[ks[0]]))
            def total(C):
                it=iter(C.values());z=ld(next(it))
                for c in it: z=[x+w for x,w in zip(z,ld(c))]
                return z
            a=time.perf_counter();S0=total(E);ta=time.perf_counter()-a;W={'sach':fit(dec(S0))};MX=max(MX,np.abs(ex(Z[te]@W['sach'])-ex(Z[te]@fit(sum(P.values())))).max())
            for fr in(.1,.3):
                bad=rng.choice(ks,int(fr*len(ks)),replace=False);F=dict(E)
                for k in bad: F[k]=enc(msg(Z[I[k]],np.log(rng.normal(45,5,len(I[k])).clip(5))))
                S1=total(F);W[f'gia {fr}']=fit(dec(S1));a=time.perf_counter();S2=S1
                for k in bad: S2=[x-w for x,w in zip(S2,ld(F[k]))]
                tx=(time.perf_counter()-a)/len(bad);W[f'xoa {fr}']=fit(dec(S2));re=fit(sum(P[k] for k in ks if k not in set(bad)));MX=max(MX,np.abs(ex(Z[te]@W[f'xoa {fr}'])-ex(Z[te]@re)).max())
            TM.append((te_*1e3,ta*1e3,tx*1e3,up/1024))
            for k,C,tt in T:
                for q in KS:
                    for nm,w in W.items(): v=ex(person(w,C[q],tt))-y[tt];R.append((s,k,q,'HE '+nm,(v**2).sum(),v.sum(),len(tt)))
                    v=ex(abrams(C[q],tt))-y[tt];R.append((s,k,q,'Abrams',(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,TM,MX),open(f'{OUT}/he_{s}.pkl','wb'))
elif mode=='xgb':
    from xgboost import XGBRegressor
    G=[dict(max_depth=a,learning_rate=b,n_estimators=c,min_child_weight=m,reg_lambda=l) for a,b,c,m,l in((3,.08,500,3,1),(4,.05,600,5,5),(5,.05,500,3,5),(6,.05,400,5,10),(6,.06,400,1,1),(8,.04,400,10,10))]
    def merf(i,g,it=2):
        o=np.zeros(len(i));_,c=np.unique(src[i],return_inverse=True);cn=np.bincount(c)
        for _ in range(it+1):
            m=XGBRegressor(**g,subsample=.8,colsample_bytree=.8,n_jobs=1).fit(X[i],t[i]-o);r=t[i]-m.predict(X[i]);o=(np.bincount(c,r)/(cn+3))[c]
        return m
    for s in map(int,sys.argv[2:]):
        R=[]
        for tr,te,T in folds(s):
            best=(9e9,None);a,b=next(GroupKFold(4,shuffle=True,random_state=1).split(tr,groups=src[tr]))
            for g in G:   # tieu chi tune: sai so SAU khi bu lech tung nguon, dung voi cach dung that
                m=XGBRegressor(**g,subsample=.8,colsample_bytree=.8,n_jobs=1).fit(X[tr[a]],t[tr[a]]);r=t[tr[b]]-m.predict(X[tr[b]]);q=sum(((r[src[tr[b]]==k]-r[src[tr[b]]==k].mean())**2).sum() for k in np.unique(src[tr[b]]))
                if q<best[0]: best=(q,g)
            for nm,m in(('XGB tune',XGBRegressor(**best[1],subsample=.8,colsample_bytree=.8,n_jobs=1).fit(X[tr],t[tr])),('XGB tune + hieu ung phong',merf(tr,best[1]))):
                l=m.predict(X)
                for k,C,tt in T:
                    for q in KS:
                        c=C[q]
                        for n2,z in ((nm,l[tt]+bu(t[c]-l[c],mix[c])),(nm+' + ca nhan hoa',person_l(l,c,tt))): v=ex(z)-y[tt];R.append((s,k,q,n2,(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,[],0),open(f'{OUT}/xgb_{s}.pkl','wb'))
elif mode=='chot':   # BAN CHOT: che + nhieu c=2 vao b, lam=1, tat ca tren CKKS that
    from mask import HE,labstat,solve_plain
    from scipy.linalg import eigh
    import secrets
    for s in map(int,sys.argv[2:]):
        R=[];TM=[];mx=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            h=HE(p-1);sr=np.random.default_rng(secrets.randbits(128));ks=np.unique(src[tr]);I={k:tr[src[tr]==k] for k in ks};rng=np.random.RandomState(7000+10*s+f);P={k:labstat(Z[I[k]],t[I[k]]) for k in ks}
            a=time.perf_counter();E={k:h.enc(*P[k]) for k in ks};te_=(time.perf_counter()-a)/len(ks);W={};tm=[]
            A_,b_,_z,_t=(sum(x) for x in zip(*P.values()));w_=np.linalg.solve(A_+np.eye(p-1),b_);sg=np.sqrt(np.mean([(x[1]-x[0]@w_)**2 for x in P.values()],0));s0=np.std([x[3]-x[2]@w_ for x in P.values()])   # thang nhieu: tham so cong khai, o day hieu chuan tu du lieu
            def total(C):
                it=iter(C.values());z=next(it)
                for c in it: z=h.lin(z,c)
                return z
            def release(C,K,ref):
                eta=sr.normal(size=h.q)*sg*2.;e0=sr.normal()*s0*2.;a=time.perf_counter();Y=h.mask(C,h.newR(sr),1.,eta);w,_=h.open_w(Y);w=np.r_[h.icpt(C,w,K,sr,e0),w];tm.append(time.perf_counter()-a);A2,b2,z2,t2=(sum(x) for x in zip(*ref));wr=np.linalg.solve(A2+np.eye(h.q),b2+eta);ref_=np.r_[(t2-z2@wr+e0)/K,wr];mx.append(np.abs(ex(Z[te]@w)-ex(Z[te]@ref_)).max());return w
            W['CHOT sach']=release(total(E),len(ks),list(P.values()))
            for fr in(.1,.3):
                bad=rng.choice(ks,int(fr*len(ks)),replace=False);F=dict(E);PF=dict(P)
                for k in bad: PF[k]=labstat(Z[I[k]],np.log(rng.normal(45,5,len(I[k])).clip(5)));F[k]=h.enc(*PF[k])
                S1=total(F);W[f'CHOT gia {fr}']=release(S1,len(ks),list(PF.values()))
                for k in bad: S1=h.lin(S1,F[k],True)
                W[f'CHOT xoa {fr}']=release(S1,len(ks)-len(bad),[P[k] for k in ks if k not in set(bad)])
            TM.append((te_*1e3,np.median(tm)*1e3,0,h.nc*1))
            for k,C,tt in T:
                for qq in KS:
                    for nm,w in W.items(): v=ex(person(w,C[qq],tt))-y[tt];R.append((s,k,qq,nm,(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,TM,max(mx)),open(f'{OUT}/chot_{s}.pkl','wb'))
elif mode=='mask':   # ban CHONG LO: ben giu khoa chi thay he da che; lam co dinh = 1 (dat truoc)
    from mask import HE,labstat,solve_plain
    from scipy.linalg import eigh
    import secrets
    for s in map(int,sys.argv[2:]):
        R=[];TM=[];mx=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            h=HE(p-1);sr=np.random.default_rng(secrets.randbits(128));ks=np.unique(src[tr]);I={k:tr[src[tr]==k] for k in ks};rng=np.random.RandomState(7000+10*s+f);P={k:labstat(Z[I[k]],t[I[k]]) for k in ks}
            a=time.perf_counter();E={k:h.enc(*P[k]) for k in ks};te_=(time.perf_counter()-a)/len(ks);W={};tm=[]
            def total(C):
                it=iter(C.values());z=next(it)
                for c in it: z=h.lin(z,c)
                return z
            def release(C,K,ref):
                a=time.perf_counter();Y=h.mask(C,sr.normal(size=(h.q,h.q)),1.);w,_=h.open_w(Y);w=np.r_[h.icpt(C,w,K,sr),w];tm.append(time.perf_counter()-a);mx.append(np.abs(ex(Z[te]@w)-ex(Z[te]@solve_plain(ref,1.))).max());return w
            W['CHE sach']=release(total(E),len(ks),list(P.values()))
            for fr in(.1,.3):
                bad=rng.choice(ks,int(fr*len(ks)),replace=False);F=dict(E);PF=dict(P)
                for k in bad: PF[k]=labstat(Z[I[k]],np.log(rng.normal(45,5,len(I[k])).clip(5)));F[k]=h.enc(*PF[k])
                S1=total(F);W[f'CHE gia {fr}']=release(S1,len(ks),list(PF.values()))
                for k in bad: S1=h.lin(S1,F[k],True)
                W[f'CHE xoa {fr}']=release(S1,len(ks)-len(bad),[P[k] for k in ks if k not in set(bad)])
            for l in(.1,.3,3,10): W[f'lam={l}']=solve_plain(list(P.values()),l)
            V=np.array([np.r_[P[k][0][np.triu_indices(p-1)],P[k][1],P[k][2],P[k][3]] for k in ks]);sd=np.sqrt((V**2).mean(0));u=np.triu_indices(p-1);q=p-1;m=len(u[0])   # nhieu cong vao tong, doi chung
            for c in(.3,1.):
                v=V.sum(0)+sr.normal(size=V.shape[1])*sd*c;A=np.zeros((q,q));A[u]=v[:m];A=A+A.T-np.diag(np.diag(A));e_,U_=np.linalg.eigh(A);A=(U_*e_.clip(0))@U_.T;w=np.linalg.solve(A+np.eye(q)*max(1.,c*np.abs(e_.min())),v[m:m+q]);W[f'NHIEU {c}']=np.r_[(v[-1]-v[m+q:-1]@w)/len(ks),w]
            TM.append((te_*1e3,np.median(tm)*1e3,0,h.nc*1))
            for k,C,tt in T:
                for qq in KS:
                    for nm,w in W.items(): v=ex(person(w,C[qq],tt))-y[tt];R.append((s,k,qq,nm,(v**2).sum(),v.sum(),len(tt)))
        pickle.dump((R,TM,max(mx)),open(f'{OUT}/mask_{s}.pkl','wb'))
elif mode=='sum2':
    import glob
    D=pd.DataFrame([r for f in glob.glob(OUT+'/[hm]*.pkl') for r in pickle.load(open(f,'rb'))[0]],columns='s k q m sse bias n'.split());M=[pickle.load(open(f,'rb')) for f in glob.glob(OUT+'/mask_*.pkl')]
    print(DS,'seed',sorted(D[D.m=='CHE sach'].s.unique().tolist()),'| chenh max HE-che vs ban ro %.1e MPa | ma hoa %.0f ms/phong, 1 lan cong bo mo hinh %.2f s, %d ct/phong'%(max(x[2] for x in M),*(np.median([z for x in M for z in x[1]],0)[[0,1]]*[1,1e-3]),M[0][1][0][3]))
    D=D[D.s.isin(D[D.m=='CHE sach'].s.unique())]
    for m in ['HE sach','CHE sach','HE gia 0.3','CHE gia 0.3','HE xoa 0.3','CHE xoa 0.3','CHE gia 0.1','CHE xoa 0.1','lam=0.1','lam=0.3','lam=3','lam=10','NHIEU 0.3','NHIEU 1.0']:
        g=D[D.m==m].groupby('q')[['sse','n']].sum();print('%-13s'%m,' '.join('k=%d %.2f'%(a,b) for a,b in np.sqrt(g.sse/g.n).items()))
elif mode=='sum3':
    import glob
    L=lambda g:[pickle.load(open(f,'rb')) for f in glob.glob(f'{OUT}/{g}_*.pkl')]
    M=L('chot');D=pd.DataFrame([r for a in M+L('he')+L('xgb')+L('mask') for r in a[0]],columns='s k q m sse bias n'.split());print('==',DS,'| ban chot',len(M),'seed | chenh max HE vs ban ro %.1e MPa | ma hoa %.0f ms/phong | 1 lan cong bo %.2f s | %d ct/phong'%(max(x[2] for x in M),*(np.median([z for x in M for z in x[1]],0)[[0,1]]*[1,1e-3]),M[0][1][0][3]))
    def cmp(m,ref,q):
        a=D[(D.m==m)&(D.q==q)].set_index(['s','k']);b=D[(D.m==ref)&(D.q==q)].set_index(['s','k']);j=a.join(b,rsuffix='_r',how='inner').groupby('k')[['sse','sse_r','n']].sum().values;g=np.random.RandomState(0);B=[]
        for _ in range(2000): u=j[g.randint(len(j),size=len(j))].sum(0);B.append(np.sqrt(u[0]/u[2])-np.sqrt(u[1]/u[2]))
        u=j.sum(0);return np.sqrt(u[0]/u[2]),np.sqrt(u[1]/u[2]),*np.percentile(B,[2.5,97.5])
    for m,ref in(('HE sach','CHOT sach'),('CHE sach','CHOT sach'),('Abrams','CHOT sach'),('XGB tune','CHOT sach'),('XGB tune + hieu ung phong','CHOT sach'),('XGB tune + hieu ung phong + ca nhan hoa','CHOT sach'),('CHOT gia 0.1','CHOT xoa 0.1'),('CHOT gia 0.3','CHOT xoa 0.3')):
        print('%-39s vs %-12s'%(m,ref),' | '.join('k=%d %.2f vs %.2f [%+.2f..%+.2f]'%(q,*cmp(m,ref,q)) for q in KS))
else:
    import glob
    A=[pickle.load(open(f,'rb')) for f in sorted(glob.glob(OUT+'/[hx]*.pkl'))];D=pd.DataFrame([r for a in A for r in a[0]],columns='s k q m sse bias n'.split());TM=np.array([x for a in A for x in a[1]])
    print('seed HE',sorted(D[D.m=='HE sach'].s.unique()),'| seed XGB',sorted(D[D.m=='XGB tune'].s.unique()),'| nguon kiem tra',D.k.nunique());print('chenh toi da HE vs ban ro/train lai: %.1e MPa | trung vi: ma hoa %.1f ms/phong, cong %.0f ms, xoa %.2f ms/phong, gui %.0f KB'%(max(a[2] for a in A),*np.median(TM,0)))
    def cmp(m,ref,q):
        a=D[(D.m==m)&(D.q==q)].set_index(['s','k']);b=D[(D.m==ref)&(D.q==q)].set_index(['s','k']);j=a.join(b,rsuffix='_r',how='inner').groupby('k')[['sse','sse_r','n']].sum().values;g=np.random.RandomState(0);B=[]
        for _ in range(2000): u=j[g.randint(len(j),size=len(j))].sum(0);B.append(np.sqrt(u[0]/u[2])-np.sqrt(u[1]/u[2]))
        u=j.sum(0);return np.sqrt(u[0]/u[2]),np.sqrt(u[1]/u[2]),*np.percentile(B,[2.5,97.5])
    for m,ref in(('Abrams','HE sach'),('XGB tune','HE sach'),('XGB tune + ca nhan hoa','HE sach'),('XGB tune + hieu ung phong','HE sach'),('XGB tune + hieu ung phong + ca nhan hoa','HE sach'),('HE gia 0.1','HE xoa 0.1'),('HE gia 0.3','HE xoa 0.3'),('HE xoa 0.3','HE sach')):
        print('%-39s vs %-11s'%(m,ref),' | '.join('k=%d %.2f vs %.2f [%+.2f..%+.2f]'%(q,*cmp(m,ref,q)) for q in KS))
