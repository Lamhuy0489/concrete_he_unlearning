"""Thi nghiem bo sung theo phan bien. DS=<bo> python phan_bien.py <seed..>
(1) tung thanh phan: tap trung / phan tan / CKKS / +mask / +noise; (2) go bo vs huan luyen lai (giu & chon lai sieu tham so); (3) dung luong, thoi gian."""
import sys,os,pickle,time,secrets
SD=list(map(int,sys.argv[1:]));sys.argv=[sys.argv[0],'none'];exec(open('gls_he.py').read().split("if ARG[0] in('ro','he')")[0])
os.makedirs('out_pb',exist_ok=True);T_=time.perf_counter
def size(E):
    n=0
    for c in E: f=f'/tmp/ct_{os.getpid()}';c.save(f);n+=os.path.getsize(f);os.remove(f)
    return n/1024
for s in SD:
    O=[];V_=[]
    for f,(tr,te,T) in enumerate(folds(s)):
        t0=T_();sel=select(tr,60+10*s+f);tsel=T_()-t0;setp(*sel);ks=np.unique(src[tr]);I={k:tr[src[tr]==k] for k in ks}
        a=T_();P={k:st_(X[I[k]],t[I[k]]) for k in ks};tst=T_()-a;TT=add(P.values());w0=so(TT);sg=np.sqrt(np.mean([(b-A@w0)**2 for A,b in P.values()],0));r=np.random.RandomState(4000+10*s+f)
        # tap trung: giai GLS tren toan bo du lieu tho, khong qua thong ke cua tung phong
        o=np.concatenate([I[k] for k in ks]);V=np.zeros((len(o),len(o)));j=0
        for k in ks: n=len(I[k]);V[j:j+n,j:j+n]=Kf(I[k],I[k],th)+th[3]*np.eye(n);j+=n
        VZ=np.linalg.solve(V,Z[o]);wc=np.linalg.solve(Z[o].T@VZ+np.diag(lv),VZ.T@t[o]);del V
        h=HE(p);sr=np.random.default_rng(secrets.randbits(128));z0=np.zeros(p);en=lambda x:h.enc(x[0],x[1],z0,0.)
        a=T_();E={k:en(P[k]) for k in ks};tenc=T_()-a;kb=size(E[ks[0]]);a=T_();S0=None
        for x in E.values(): S0=x if S0 is None else h.lin(S0,x)
        tsum=T_()-a
        def opn(C): M=np.concatenate([h.dec(c) for c in C]).reshape(-1,h.bs)[:p];return np.linalg.solve(M[:,:p]+np.diag(lv),M[:,p])
        def rel(C,eta): R_=h.newR(sr);cd=np.linalg.cond(R_);a=T_();Y=h.mask(C,R_,lv,eta);tm=T_()-a;a=T_();w,_=h.open_w(Y);return w,tm,T_()-a,cd,size(Y)
        nz=lambda:r.normal(size=p)*sg*CN
        W={'phan tan, ban ro':w0,'tap trung':wc,'CKKS':opn(S0)};W['CKKS+mask'],*_=rel(S0,0*sg);W['CKKS+mask+noise'],tm,to,cd,kbr=rel(S0,nz())
        big=sorted(ks,key=lambda k:-np.trace(P[k][0]))[:int(.1*len(ks))];inf={}
        for nm,bad in(('1 nguon',[r.choice(ks)]),('10% lon nhat',big)):
            a=T_();C=S0
            for k in bad: C=h.lin(C,E[k],True)
            ts_=(T_()-a)/len(bad);b=set(bad);keep=[k for k in ks if k not in b];G=add([P[k] for k in keep]);trk=tr[~np.isin(src[tr],list(b))]
            # huan luyen lai tu dau tren du lieu con lai: tinh lai thong ke
            a=T_();G2=add([st_(X[I[k]],t[I[k]]) for k in keep]);wr=so(G2);trt=T_()-a
            W[nm+'|go bo, CKKS+mask']=rel(C,0*sg)[0];e=nz();W[nm+'|go bo, CKKS+mask+noise']=rel(C,e)[0];W[nm+'|huan luyen lai']=wr
            old=(th,LA,lv);se2=select(trk,60+10*s+f);setp(*se2);wq=so(add([st_(X[I[k]],t[I[k]]) for k in keep]));W[nm+'|huan luyen lai, chon lai tham so']=(wq,se2);setp(old[0],old[1]);inf[nm]=(ts_,trt,se2!=sel,se2,len(bad),len(keep))
        ref={k:W['phan tan, ban ro'] if '|' not in k else W[k.split('|')[0]+'|huan luyen lai'] for k in W}
        for nm,w in W.items():
            tw=th,LA
            if isinstance(w,tuple): w,se2=w;setp(*se2)
            for k,C,tt in T:
                v=ex(blup(Z,w,C[KS[-2] if DS=='bcc' else KS[-1]],tt,th));O.append((s,f,nm,k,tt,v))
            setp(*tw);V_.append((s,f,nm,np.linalg.norm(w-ref[nm])/np.linalg.norm(ref[nm]),np.abs(ex(Z[te]@w)-ex(Z[te]@ref[nm])).max()))
        V_.append(('tg',s,f,dict(K=len(ks),p=p,nc=h.nc,kb=kb,kbr=kbr,tst=tst/len(ks),tenc=tenc/len(ks),tsum=tsum,mask=tm,open=to,cond=cd,tsel=tsel,inf=inf,sel=sel)))
    pickle.dump((O,V_),open(f'out_pb/{DS}_{s}.pkl','wb'));print(DS,s,'xong',flush=True)
