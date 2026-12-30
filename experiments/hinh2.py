import sys,pickle,glob,json,numpy as np,pandas as pd
from chi_tiet import ld
o=ld('bcc',3);g=o[(o.nm=='moi')&(o.age==28)].groupby(['k','mix'])[['y','v']].mean();g.to_csv('hinh2a.csv',index=False);print('diem',len(g),'tuong quan',np.corrcoef(g.y,g.v)[0,1],'trong +-20%%: %.0f%%'%(100*(abs(g.v/g.y-1)<=.2).mean()))
f=lambda p:[x for a in glob.glob(p) for x in pickle.load(open(a,'rb'))[0]]
H=pd.DataFrame(f('out_gls/he_*.pkl'),columns='s k q m sse b n'.split());R=pd.DataFrame(f('out/he_*.pkl')+f('out_better/ref_*.pkl'),columns=H.columns);R=R[R.s<5]
O={}
for nm,D,m in(('p',H,'sach|-|truoc'),('a',R,'Abrams'),('x',R,'XGB tho + hieu ung phong GP + BLUP')):
    for q in(1,2,3,5):
        a=D[(D.m==m)&(D.q==q)].groupby('k')[['sse','n']].sum().values;z=np.random.RandomState(0);B=[(lambda u:np.sqrt(u[0]/u[1]))(a[z.randint(len(a),size=len(a))].sum(0)) for _ in range(2000)];O.setdefault(nm,[]).append((q,round(np.sqrt(a[:,0].sum()/a[:,1].sum()),2),*np.percentile(B,[2.5,97.5]).round(2)))
print(O);json.dump({k:[[float(x) for x in r] for r in v] for k,v in O.items()},open('hinh2b.json','w'))
