"""Khong bao ve: giai ma tong truoc va sau khi go nguon j cho dung A_j, b_j. Ben giu khoa doc trung binh (co trong so GLS) cua nguon j tu hang dau A_j va phan tu dau b_j.
In R2 so voi trung binh that cua nguon. DS=<bo> python ro_ri_khong_bao_ve.py"""
import sys;sys.argv=['x','none'];exec(open('gls_he.py').read().split("if ARG[0] in('ro','he')")[0])
setp(*select(np.arange(len(y)),1));L=[np.where(src==k)[0] for k in range(src.max()+1)];G=basis(X,names)[1];P=[st_(X[i],t[i]) for i in L]
r2=lambda a,v:1-((a-v)**2).sum()/((a-a.mean())**2).sum();o=[]
for nm,k in(('N/CKD','wb'),('CKD','B')):
    j=names.index(k);q=int(np.where(G==j)[0][0]);a,b=PUB[k];o.append('%s %.2f'%(nm,r2(np.array([X[i][:,j].mean() for i in L]),np.array([a+(b-a)*A[0,q]/A[0,0] for A,_ in P]))))
o.append('cuong do %.2f'%r2(np.array([y[i].mean() for i in L]),np.array([np.exp(b[0]/A[0,0]) for A,b in P])));print(DS,'khong bao ve | R2',' | '.join(o))
