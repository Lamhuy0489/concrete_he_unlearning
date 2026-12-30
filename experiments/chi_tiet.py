"""Phan tich chi tiet theo phan bien: 28 ngay, R2/MAE/lech, theo khoang cuong do, theo cap phoi, ma tran nham lan. Doc out_kt/<bo>_goc_*.pkl"""
import pickle,glob,numpy as np,pandas as pd
def ld(D,q0):
    d=pd.read_csv(D+'.csv');S=['slag','fly_ash','silica_fume','limestone','calcined_clay','other_scm'];B=d.cement+d[S].sum(axis=1);o=[]
    for f in sorted(glob.glob(f'out_kt/{D}_goc_*.pkl')):
        for s,k,q,nm,tt,v in pickle.load(open(f,'rb'))[0]:
            if q==q0: o.append(pd.DataFrame(dict(s=s,k=k,nm=nm,i=tt,v=v)))
    o=pd.concat(o);o['y']=d.fc_MPa.values[o.i];o['age']=d.age_d.values[o.i];o['mix']=d.mix.values[o.i]
    for a in S: o[a]=(d[a]/B).values[o.i]
    o['wb']=(d.water/B).values[o.i];o['scm']=o[S].sum(axis=1);return o
def m(g): e=g.v-g.y;return 'n %d nguon %d RMSE %.2f MAE %.2f R2 %.2f lech %+.2f'%(len(g),g.k.nunique(),np.sqrt((e**2).mean()),e.abs().mean(),1-(e**2).sum()/((g.y-g.y.mean())**2).sum(),e.mean())
if __name__=='__main__':
    for D,q in(('bcc',3),('plants',2),('unsw',3)):
        o=ld(D,q);print('=====',D)
        for nm in('moi','abrams'):
            g=o[o.nm==nm];print(nm,'| tat ca:',m(g));h=g[g.age==28];print('   28 ngay:',m(h))
            for a,b in((0,20),(20,30),(30,40),(40,60),(60,80),(80,200)):
                z=h[(h.y>=a)&(h.y<b)];z2=h[(h.v>=a)&(h.v<b)]
                if len(z)>9: print('   28d do %d-%d: %s || theo du doan: %s'%(a,b,m(z),m(z2) if len(z2)>9 else '-'))
            for a,b in((0,.35),(.35,.45),(.45,.6),(.6,2)):
                z=h[(h.wb>=a)&(h.wb<b)]
                if len(z)>9: print('   28d N/CKD %.2f-%.2f: %s'%(a,b,m(z)))
            M=['slag','fly_ash','silica_fume','limestone','calcined_clay','other_scm'];on=(h[M]>.005).sum(axis=1)
            for a,z in [('khong phu gia',h[on==0])]+[('chi '+c,h[(on==1)&(h[c]>.005)]) for c in M]+[('>=2 loai',h[on>=2]),('thay the >=50%',h[h.scm>=.5])]:
                if len(z)>9: print('   28d %-20s %s'%(a,m(z)))
            c=h.groupby(['s','k','mix'])[['y','v']].mean();T=40;tp=((c.y>=T)&(c.v>=T)).sum();fp=((c.y<T)&(c.v>=T)).sum();fn=((c.y>=T)&(c.v<T)).sum();tn=((c.y<T)&(c.v<T)).sum();N=len(c)
            print('   NHAM LAN T=40 (5 lan chia gop): n=%d TP %d FP %d FN %d TN %d | %% TP %.1f FP %.1f FN %.1f TN %.1f | sai %.1f | FP/doan dat %.1f FN/doan truot %.1f'%(N,tp,fp,fn,tn,*[100*x/N for x in(tp,fp,fn,tn,fp+fn)],100*fp/(tp+fp),100*fn/(fn+tn)))
