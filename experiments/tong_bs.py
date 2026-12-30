"""python tong_bs.py : tong hop thi nghiem bo sung (RMSE, MAE gop; 95% CI bootstrap theo nguon cua hieu so voi 'De xuat'; Wilcoxon theo nguon)"""
import pickle,glob,numpy as np,pandas as pd
from scipy.stats import wilcoxon
Q=dict(bcc=3,plants=2,unsw=3)
def nap(ds,m): return [pickle.load(open(f,'rb')) for f in sorted(glob.glob(f'out_bs/{ds}_{m}_[0-9]*.pkl'))]
def df(L): return pd.DataFrame([x for r in L for x in r],columns='s k q m sse sae n'.split())
rm=lambda a:np.sqrt(a[:,0].sum()/a[:,1].sum())
def hieu(A,B,nb=2000):   # RMSE(A)-RMSE(B)
    a=A.groupby('k')[['sse','n']].sum();b=B.groupby('k')[['sse','n']].sum().loc[a.index];a,b=a.values,b.values;z=np.random.RandomState(0);o=[]
    for _ in range(nb): i=z.randint(len(a),size=len(a));o.append(rm(a[i])-rm(b[i]))
    pa,pb=[np.sqrt(v[:,0]/v[:,1]) for v in(a,b)];pv=wilcoxon(pa,pb).pvalue if np.abs(pa-pb).max()>0 else 1.
    return '[%+.2f, %+.2f] p=%.1e thang %d/%d nguon'%(*np.percentile(o,[2.5,97.5]),pv,(pb<pa).sum(),len(a))
for ds in Q:
    L=nap(ds,'ablation')
    if not L: continue
    D=df([x[0] for x in L]);P=D[D.m=='De xuat'];print('=====',ds,'| so lan lap',D.s.nunique())
    B=nap(ds,'baseline');E=df(B) if B else D[:0];AL=pd.concat([D,E[E.k>=0]])
    for m in AL.m.unique():
        a=AL[(AL.m==m)&(AL.q==Q[ds])];b=P[(P.q==Q[ds])&P.s.isin(a.s.unique())]
        r=' '.join('m=%d %.2f'%(q,rm(g[['sse','n']].values)) for q,g in AL[AL.m==m].groupby('q'));print('%-42s %d lan RMSE %.2f MAE %.2f | %s %s'%(m,a.s.nunique(),rm(a[['sse','n']].values),a.sae.sum()/a.n.sum(),r,'' if m=='De xuat' else hieu(a,b)))
    if len(E): print('   ',E[E.k<0].m.value_counts().to_dict())
    C=pd.DataFrame([x for l in L for x in l[1]],columns='s k q a in_ w lo n'.split());C=C[C.q==Q[ds]]
    for a,g in C.groupby('a'):
        u=g.groupby('k')[['in_','n']].sum().values;print('   khoang %d%%: bao phu %.1f%%, be rong TB %.1f MPa, duoi can duoi %.1f%%, bao phu trung vi theo nguon %.0f%%'%(a,100*g.in_.sum()/g.n.sum(),g.w.sum()/g.n.sum(),100*g.lo.sum()/g.n.sum(),100*np.median(u[:,0]/u[:,1])))
    for md,lb in(('sophong','so phong'),('noise','noise c')):
        N=nap(ds,md)
        if N:
            N=df(N);ab=D[(D.m=='Cong thuc tai cho')&(D.q==Q[ds])&D.s.isin(N.s.unique())];print('  ',lb,N.s.nunique(),'lan (hieu = cong thuc tai cho - phuong an)' if md=='sophong' else 'lan')
            for v,g in N.groupby('m'): print('     %-5s RMSE %.2f MAE %.2f'%(v,rm(g[['sse','n']].values),g.sae.sum()/g.n.sum()),hieu(ab,g) if md=='sophong' else hieu(g,N[N.m==0]) if v else '')
