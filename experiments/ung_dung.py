"""Ung dung: sang loc cap phoi truoc khi tron thu, va bien an toan can cong them (28 ngay). Doc du doan trong out_kt (ban ro, 5 lan chia)."""
import pickle,glob,numpy as np,pandas as pd
for D,q0 in(('bcc',3),('plants',2),('unsw',3)):
    d=pd.read_csv(D+'.csv');y=d.fc_MPa.values;age=d.age_d.values;mix=d.mix.values;R={}
    for f in sorted(glob.glob(f'out_kt/{D}_goc_*.pkl')):
        for s,k,q,nm,tt,v in pickle.load(open(f,'rb'))[0]:
            if q==q0:
                g=pd.DataFrame(dict(m=mix[tt],y=y[tt],v=v))[age[tt]==28].groupby('m').mean();g['k']=k;g['s']=s;R.setdefault(nm,[]).append(g)
    R={a:pd.concat(b) for a,b in R.items()};print('==',D,'cap phoi 28 ngay danh gia (5 lan):',len(R['moi']),'nguon',R['moi'].k.nunique())
    def boot(fn,n=1000):
        ks=R['moi'].k.unique();G={a:{k:x[['y','v']].values for k,x in b.groupby('k')} for a,b in R.items()};z=np.random.RandomState(0);o=[]
        for _ in range(n):
            c=z.choice(ks,len(ks));P={a:np.vstack([G[a][k] for k in c]) for a in G};o.append(fn(P['abrams'])-fn(P['moi']))
        return np.percentile(o,[2.5,97.5]).round(2)
    A={a:b[['y','v']].values for a,b in R.items()}
    for T in(30,40,50,60):
        f=lambda P:100*np.mean((P[:,1]>=T)!=(P[:,0]>=T));fp=lambda P:100*np.mean(P[P[:,1]>=T,0]<T);fn=lambda P:100*np.mean(P[P[:,1]<T,0]>=T)
        print('  T=%d dat that %.0f%% | phan loai sai: moi %.1f abrams %.1f hieu CI %s | trong nhom doan DAT, thuc te khong dat: moi %.1f abrams %.1f CI %s | doan TRUOT ma dat: %.1f / %.1f'%(T,100*np.mean(A['moi'][:,0]>=T),f(A['moi']),f(A['abrams']),boot(f),fp(A['moi']),fp(A['abrams']),boot(fp),fn(A['moi']),fn(A['abrams'])))
    for qn in(90,95):
        f=lambda P:np.percentile(P[:,1]-P[:,0],qn);print('  bien can tru de %d%% cap phoi dat: moi %.1f abrams %.1f MPa, hieu CI %s'%(qn,f(A['moi']),f(A['abrams']),boot(f)))
