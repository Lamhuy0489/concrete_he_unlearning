"""python phan_bien2.py thuc <seed..>: (a) hieu chinh bang mau tuoi <=28 ngay roi du doan 28 ngay; (b) muc noise lay tu 20% nguon coi la cong khai; (c) doi nguoc log: them s2/2; (d) khong noise
python phan_bien2.py lap <J..>: tan cong khi cung mot trang thai bi cong bo J lan (ben giu khoa lay trung binh nghiem)"""
import sys,os,pickle
MD=sys.argv[1];AR=list(map(int,sys.argv[2:]));sys.argv=[sys.argv[0],'none'];src0=open('gls_he.py').read();exec(src0.split("if ARG[0] in('ro','he')")[0])
os.makedirs('out_pb',exist_ok=True)
if MD=='thuc':
    q=KS[-2] if DS=='bcc' else KS[-1]
    for s in AR:
        O=[]
        for f,(tr,te,T) in enumerate(folds(s)):
            setp(*select(tr,60+10*s+f));ks=np.unique(src[tr]);P={k:st_(X[tr[src[tr]==k]],t[tr[src[tr]==k]]) for k in ks};TT=add(P.values());w0=so(TT);G={k:b-A@w0 for k,(A,b) in P.items()};sg=np.sqrt(np.mean([g**2 for g in G.values()],0));z=np.random.RandomState(4000+10*s+f).normal(size=p);w=so(TT,z*sg*CN)
            pub=np.random.RandomState(s*10+f).choice(ks,int(.2*len(ks)),replace=False);wp=so(add([P[k] for k in pub]));sp_=np.sqrt(np.mean([(P[k][1]-P[k][0]@wp)**2 for k in pub],0));w2=so(TT,z*sp_*CN)
            for k,C,tt in T:
                c=C[q];O.append((s,k,'ban chot',tt,ex(blup(Z,w,c,tt,th))));O.append((s,k,'khong noise',tt,ex(blup(Z,w0,c,tt,th))));O.append((s,k,'noise tu 20% cong khai',tt,ex(blup(Z,w2,c,tt,th))))
                Kc=Kf(c,c,th)+th[3]*np.eye(len(c));kt=Kf(tt,c,th);v=th[0]+th[1]-np.einsum('ij,ji->i',kt,np.linalg.solve(Kc,kt.T));O.append((s,k,'ban chot, bu log s2/2',tt,ex(blup(Z,w,c,tt,th)+v/2)))
                e_=c[age[c]<=28]
                if len(e_): O.append((s,k,'hieu chinh <=28 ngay',tt,ex(blup(Z,w,e_,tt,th))));O.append((s,k,'Abrams <=28 ngay',tt,ex(abrams(e_,tt))))
                O.append((s,k,'Abrams',tt,ex(abrams(c,tt))))
        pickle.dump(O,open(f'out_pb/{DS}_thuc_{s}.pkl','wb'))
else:
    a=src0.split("elif ARG[0]=='attack':")[1].split("\nelse:")[0];import textwrap;MA_=textwrap.dedent(a)
    for J in AR:
        # J lan cong bo doc lap cua cung trang thai: nghiem trung binh co noise /sqrt(J); phuong sai cot tinh tren J ma tran che
        MB_=MA_.replace("def rl(M,b,c): return np.linalg.solve(M,b+rng.normal(size=p)*sg*c),((rng.normal(size=(p,p))@M)**2).mean(0)",f"def rl(M,b,c): return np.linalg.solve(M,b+rng.normal(size=p)*sg*c/np.sqrt({J})),np.mean([((rng.normal(size=(p,p))@M)**2).mean(0) for _ in range({min(J,20)})],0)");assert MB_!=MA_
        if os.environ.get('PUB'): MB_=MB_.replace('sg=np.sqrt(np.mean([(b-A@w0)**2 for A,b in P],0))+1e-9','PB_=np.random.RandomState(5).choice(K,int(.2*K),replace=False);w9=so(add([P[k] for k in PB_]));sg=np.sqrt(np.mean([(P[k][1]-P[k][0]@w9)**2 for k in PB_],0))+1e-9')
        ARG=['attack','2'];print('J=%d'%J,end=' ');exec(MB_)
