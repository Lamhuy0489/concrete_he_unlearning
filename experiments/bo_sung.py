"""Thi nghiem bo sung (ban ro, tru muc quymo). DS=<bcc|plants|unsw> python bo_sung.py <muc> <seed..>
 ablation : bo tung thanh phan cua mo hinh; khoang du doan 90%
 sophong  : so phong tham gia (chon lai sieu tham so cho tung co)
 noise    : RMSE theo muc noise c
 baseline : Random Forest, CatBoost, MLP gop du lieu tho (cung buoc hieu chinh BLUP)
 quymo    : CKKS that, toi 1.000 phong: thoi gian, dung luong, sai so sau khi go lan luot
 locv     : tan cong khi ben giu khoa thay ca 60 cong bo cua buoc chon tham so"""
import sys,os,pickle
MD=sys.argv[1];AR=sys.argv[2:];sys.argv=[sys.argv[0],'none'];src0=open('gls_he.py').read();exec(src0.split("if ARG[0] in('ro','he')")[0])
os.makedirs('out_bs',exist_ok=True);q0=KS[-2] if DS=='bcc' else KS[-1]
chon=lambda s:pickle.load(open(f'{OG}/he_{s}.pkl','rb'))[3]
def lab_(tr): return {k:tr[src[tr]==k] for k in np.unique(src[tr])}
def noi(TT,P,w0,s,f,c=CN): sg=np.sqrt(np.mean([(b-A@w0)**2 for A,b in P.values()],0));return np.random.RandomState(4000+10*s+f).normal(size=p)*sg*c
def luu(R,s): pickle.dump(R,open(f'out_bs/{DS}_{MD}_{s}.pkl','wb'))
def du(R,s,k,q,nm,v,tt): e_=ex(v)-y[tt];R.append((s,k,q,nm,(e_**2).sum(),np.abs(e_).sum(),len(tt)))
if MD=='ablation':
    j0=[names.index(a) for a in('wb','logage') if a in names];b0=np.array([-2.5,.25][:len(j0)])
    for s in map(int,AR):
        R=[];CV=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            c_,l_=chon(s)[f];setp(c_,l_);L=lab_(tr);P={k:st_(X[i],t[i]) for k,i in L.items()};TT=add(P.values());w0=so(TT);w=so(TT,noi(TT,P,w0,s,f))
            tv=th[0]+th[1]+th[3];Po=[(Z[i].T@Z[i]/tv,Z[i].T@t[i]/tv) for i in L.values()];wo=so(add(Po))                     # khong lam trang theo phong
            t0=(th[0],0.,th[2],th[1]+th[3],th[4]);S0=add(list(gls(Z,L,t0).values()));ws=so(S0)                             # chi lech chung cua phong, khong co GP
            m_=X[:,j0]@b0
            Ms=float(np.log(35.))
            for k,C,tt in T:
                for q in KS:
                    c=C[q];du(R,s,k,q,'De xuat',blup(Z,w,c,tt,th),tt);du(R,s,k,q,'Khong hieu chinh (chi xu huong chung)',Z[tt]@w0,tt)
                    du(R,s,k,q,'Chi hieu chinh do lech (bo GP)',blup(Z,ws,c,tt,t0),tt);du(R,s,k,q,'Khong xet hieu ung phong khi huan luyen',blup(Z,wo,c,tt,th),tt)
                    K1=Kf(c,c,th)+10.+th[3]*np.eye(len(c));du(R,s,k,q,'Khong chia se: cong thuc cong khai + GP',m_[tt]+(Kf(tt,c,th)+10.)@np.linalg.solve(K1,t[c]-m_[c]),tt);du(R,s,k,q,'Cong thuc tai cho',abrams(c,tt),tt)
                    # khoang du doan: phuong sai BLUP + sai so do, bo qua bat dinh cua w va dung ca bat dinh cua w
                    Kc=Kf(c,c,th)+th[3]*np.eye(len(c));kt=Kf(tt,c,th);G=np.linalg.solve(Kc,kt.T).T;v0=th[0]+th[1]-np.einsum('ij,ij->i',G,kt)+th[3];D_=Z[tt]-G@Z[c];Mi=np.linalg.inv(TT[0]+np.diag(lv));v1=v0+np.einsum('ij,jk,ik->i',D_,Mi,D_);u_=blup(Z,w,c,tt,th)
                    for a_,z_ in((80,1.2816),(90,1.6449),(95,1.96)):
                        lo,hi=np.exp(u_-z_*np.sqrt(v1)),np.exp(u_+z_*np.sqrt(v1));CV.append((s,k,q,a_,((y[tt]>=lo)&(y[tt]<=hi)).sum(),(hi-lo).sum(),(y[tt]<lo).sum(),len(tt)))
        luu((R,CV),s)
elif MD=='sophong':
    for s in map(int,AR):
        R=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            ks=np.unique(src[tr]);o=np.random.RandomState(900+10*s+f).permutation(ks)
            for n in [n for n in(5,10,20,40,80,160) if n<len(ks)]+[len(ks)]:
                t_=tr[np.isin(src[tr],o[:n])]
                try: setp(*select(t_,60+10*s+f)) if n>=10 and tasks(t_,55) else setp(CAND[3],10.)
                except Exception: setp(CAND[3],10.)
                P={k:st_(X[i],t[i]) for k,i in lab_(t_).items()};TT=add(P.values());w0=so(TT);w=so(TT,noi(TT,P,w0,s,f))
                for k,C,tt in T: du(R,s,k,q0,n if n<len(ks) else 999,blup(Z,w,C[q0],tt,th),tt)
        luu(R,s)
elif MD=='noise':
    for s in map(int,AR):
        R=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            setp(*chon(s)[f]);P={k:st_(X[i],t[i]) for k,i in lab_(tr).items()};TT=add(P.values());w0=so(TT)
            for c in(0,.5,1,2,4,8,16):
                w=so(TT,noi(TT,P,w0,s,f,c))
                for k,C,tt in T: du(R,s,k,q0,c,blup(Z,w,C[q0],tt,th),tt)
        luu(R,s)
elif MD=='baseline':
    import torch;from sklearn.ensemble import RandomForestRegressor;from catboost import CatBoostRegressor;torch.set_num_threads(1)
    XU=torch.tensor(U,dtype=torch.float32);H=64
    def init(g): return [torch.randn(U.shape[1],H,generator=g)*np.sqrt(2/U.shape[1]),torch.zeros(1,H),torch.randn(H,H,generator=g)*np.sqrt(2/H),torch.zeros(1,H),torch.randn(H,1,generator=g)*np.sqrt(1/H),torch.zeros(1,1)]
    fw=lambda W,x:torch.relu(torch.relu(x@W[0]+W[1])@W[2]+W[3])@W[4]+W[5]
    def mlp(i,lr,ep,sd=0):
        g=torch.Generator().manual_seed(sd);W=[a.requires_grad_() for a in init(g)];o=torch.optim.Adam(W,lr,weight_decay=1e-5);m=t[i].mean();ty=torch.tensor(t[i]-m,dtype=torch.float32)[:,None];xi=XU[i]
        for _ in range(ep):
            for b in torch.randperm(len(i),generator=g).split(128): o.zero_grad();((fw(W,xi[b])-ty[b])**2).mean().backward();o.step()
        with torch.no_grad(): return fw(W,XU)[:,0].double().numpy()+m
    bl=lambda l:lambda c,tt:l[tt]+Kf(tt,c,th)@np.linalg.solve(Kf(c,c,th)+th[3]*np.eye(len(c)),t[c]-l[c])
    FT=dict(RF=(lambda g,i:RandomForestRegressor(300,min_samples_leaf=g[0],max_features=g[1],n_jobs=1,random_state=0).fit(X[i],t[i]).predict(X),[(a,b) for a in(1,3) for b in(.4,.8)]),
     CatBoost=(lambda g,i:CatBoostRegressor(depth=g[0],iterations=g[1],learning_rate=g[2],l2_leaf_reg=3,verbose=0,thread_count=1,random_seed=0,allow_writing_files=False).fit(X[i],t[i]).predict(X),[(4,500,.05),(6,500,.05),(6,1000,.05),(8,500,.05)]),
     MLP=(lambda g,i:mlp(i,*g),[(1e-3,60),(3e-3,60),(1e-3,150),(3e-3,150)]))
    for s in map(int,AR):
        R=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            setp(*chon(s)[f]);a,b=next(GroupKFold(4,shuffle=True,random_state=1).split(tr,groups=src[tr]));Ti=tasks(tr[b],77)
            for nm,(F,G) in FT.items():
                sc=[]
                for g in G: z=score(bl(F(g,tr[a])),Ti);sc.append(z if np.isfinite(z) else 9e9)
                g=G[int(np.argmin(sc))];h_=bl(F(g,tr));R.append((s,-1,f,nm+' chon '+str(g),0,0,0))
                for k,C,tt in T:
                    for q in KS: du(R,s,k,q,nm,h_(C[q],tt),tt)
        luu(R,s)
elif MD=='quymo':
    setp((.03,.1,.5,.01,.5),10.);K0=np.unique(src);P=[st_(X[src==k],t[src==k]) for k in K0];h=HE(p);sr=np.random.default_rng(secrets.randbits(128));z0=np.zeros(p)
    for n in(50,200,1000):
        I=[i%len(P) for i in range(n)];en=lambda j:h.enc(P[j][0],P[j][1],z0,0.);S=None;Pt=[np.zeros((p,p)),np.zeros(p)];keep=[];ta=0
        for j in I:
            E=en(j);a=time.perf_counter();S=E if S is None else h.lin(S,E);ta+=time.perf_counter()-a;Pt[0]=Pt[0]+P[j][0];Pt[1]=Pt[1]+P[j][1]
            if len(keep)<n//2: keep.append((j,E))
        a=time.perf_counter();w,_=h.open_w(h.mask(S,h.newR(sr),lv,0.));tr_=time.perf_counter()-a;d0=np.abs(ex(Z@w)-ex(Z@so(Pt))).max();a=time.perf_counter()
        for j,E in keep: S=h.lin(S,E,True);Pt[0]=Pt[0]-P[j][0];Pt[1]=Pt[1]-P[j][1]
        tx=time.perf_counter()-a;w,_=h.open_w(h.mask(S,h.newR(sr),lv,0.));print('QUYMO',DS,'%d phong | cong %.2f s | cong bo %.2f s | go %d phong %.2f s | chenh max %.1e -> sau go %.1e MPa'%(n,ta,tr_,len(keep),tx,d0,np.abs(ex(Z@w)-ex(Z@so(Pt))).max()),flush=True)
elif MD=='locv':
    import textwrap;a=textwrap.dedent(src0.split("elif ARG[0]=='attack':")[1].split("\nelse:")[0])
    # truoc khi go: 60 cong bo cua buoc chon + 1 = noise trung binh /sqrt(61) (gia dinh bat loi nhat: tat ca cung mot trang thai); sau khi go: 1 cong bo
    b_=a.replace("def rl(M,b,c): return np.linalg.solve(M,b+rng.normal(size=p)*sg*c),((rng.normal(size=(p,p))@M)**2).mean(0)","def rl(M,b,c,J=1): return np.linalg.solve(M,b+rng.normal(size=p)*sg*c/np.sqrt(J)),np.mean([((rng.normal(size=(p,p))@M)**2).mean(0) for _ in range(min(J,20))],0)").replace("w1,g1=rl(M0,TT[1],c)","w1,g1=rl(M0,TT[1],c,61)");assert b_.count('J=1')==1 and 'c,61' in b_
    ARG=['attack']+AR;print('LOCV',end=' ');exec(b_)
