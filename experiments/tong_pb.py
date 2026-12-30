import pickle,glob,numpy as np,pandas as pd,sys
Y={D:pd.read_csv(D+'.csv').fc_MPa.values for D in('bcc','plants','unsw')};AG={D:pd.read_csv(D+'.csv').age_d.values for D in Y}
def boot(a,b,n=1000):  # a,b: DataFrame k,sse,n -> hieu RMSE a-b
    a,b=a.groupby('k')[['sse','n']].sum(),b.groupby('k')[['sse','n']].sum();ix=a.index.intersection(b.index);a,b=a.loc[ix].values,b.loc[ix].values;z=np.random.RandomState(0);o=[]
    for _ in range(n): i=z.randint(len(a),size=len(a));o.append(np.sqrt(a[i,0].sum()/a[i,1].sum())-np.sqrt(b[i,0].sum()/b[i,1].sum()))
    return np.percentile(o,[2.5,97.5]).round(2)
for D in('bcc','plants','unsw'):
    F=sorted(glob.glob(f'out_pb/{D}_[0-9].pkl'));print('=====',D,len(F),'seed')
    if F:
        A=[pickle.load(open(f,'rb')) for f in F];R=pd.DataFrame([(nm,k,((v-Y[D][tt])**2).sum(),abs(v-Y[D][tt]).sum(),len(tt)) for a in A for s,f,nm,k,tt,v in a[0]],columns='nm k sse sae n'.split());V=pd.DataFrame([x for a in A for x in a[1] if x[0]!='tg'],columns='s f nm dw dy'.split());TG=[x[3] for a in A for x in a[1] if x[0]=='tg']
        for nm in R.nm.unique():
            g=R[R.nm==nm];v=V[V.nm==nm];rf='phan tan, ban ro' if '|' not in nm else nm.split('|')[0]+'|huan luyen lai';print('%-46s RMSE %.3f MAE %.3f hieu CI %s | lech tham so tuong doi med %.1e max %.1e | lech du doan max: med %.1e max %.1e MPa'%(nm,np.sqrt(g.sse.sum()/g.n.sum()),g.sae.sum()/g.n.sum(),boot(g,R[R.nm==rf]),v.dw.median(),v.dw.max(),v.dy.median(),v.dy.max()))
        md=lambda k:np.median([x[k] for x in TG]);print('K %d p %d ct %d | gui %.0f KB/nguon, he che %.0f KB | thong ke %.1f ms, ma hoa %.1f ms/nguon, cong tong %.0f ms, che %.2f s, giai %.3f s, chon tham so (ban ro) %.0f s, cond R med %.0f max %.0f'%(*[md(k) for k in('K','p','nc','kb','kbr')],md('tst')*1e3,md('tenc')*1e3,md('tsum')*1e3,md('mask'),md('open'),md('tsel'),md('cond'),max(x['cond'] for x in TG)))
        for nm in('1 nguon','10% lon nhat'): print('  ',nm,'tru %.2f ms/nguon | tinh lai thong ke ban ro %.2f s | doi tham so khi chon lai %d/%d fold | so nguon go %d con %d'%(np.median([x['inf'][nm][0] for x in TG])*1e3,np.median([x['inf'][nm][1] for x in TG]),sum(x['inf'][nm][2] for x in TG),len(TG),np.median([x['inf'][nm][4] for x in TG]),np.median([x['inf'][nm][5] for x in TG])))
    F=sorted(glob.glob(f'out_pb/{D}_thuc_*.pkl'))
    if F:
        R=pd.DataFrame([(nm,k,a,((v-Y[D][tt])[m]**2).sum(),(v-Y[D][tt])[m].sum(),m.sum()) for f in F for s,k,nm,tt,v in pickle.load(open(f,'rb')) for a,m in(('tat ca',np.ones(len(tt),bool)),('28d',AG[D][tt]==28),('28d do<30',(AG[D][tt]==28)&(Y[D][tt]<30)))],columns='nm k a sse b n'.split());print('thuc',len(F))
        for nm in R.nm.unique(): print('  %-24s'%nm,' | '.join('%s RMSE %.2f lech %+.2f %s'%(a,np.sqrt(g.sse.sum()/g.n.sum()),g.b.sum()/g.n.sum(),boot(g,R[(R.nm=='ban chot')&(R.a==a)])) for a in('tat ca','28d','28d do<30') for g in [R[(R.nm==nm)&(R.a==a)]]))
    O=pd.DataFrame([x for f in glob.glob(f"{'out' if D=='bcc' else 'out_'+D}_better/ref_*.pkl") for x in pickle.load(open(f,'rb'))[0]],columns='s k q m sse b n'.split());q={'bcc':3,'plants':2,'unsw':3}[D]
    H=pd.DataFrame([x for f in glob.glob(f"{'out' if D=='bcc' else 'out_'+D}_gls/he_*.pkl") for x in pickle.load(open(f,'rb'))[0]],columns='s k q m sse b n'.split());H=H[(H.m=='sach|-|truoc')&(H.q==q)]
    for nm in('XGB tho + hieu ung phong GP + BLUP','GP gop du lieu tho (moc tran)'):
        g=O[(O.m==nm)&(O.q==q)];h=H[H.s.isin(g.s.unique())];print('  %-38s seed %s RMSE %.2f vs %.2f CI %s'%(nm,sorted(g.s.unique()),np.sqrt(g.sse.sum()/g.n.sum()),np.sqrt(h.sse.sum()/h.n.sum()),boot(g,h)))
