"""python prep.py <thu muc ConcreteBench/data> -> bcc.csv, plants.csv, unsw.csv"""
import sys,pandas as pd,numpy as np
D=sys.argv[1];c=pd.concat([pd.read_csv(f'{D}/records_{t}.csv',low_memory=False) for t in('core','ext')],ignore_index=True)
bad=c[['flag_replicate_stats_inconsistent','flag_augmented','flag_error','flag_volume_impossible','flag_aggregate_packing']].fillna(False).astype(bool).any(axis=1)
S=['slag','fly_ash','silica_fume','limestone','calcined_clay','other_scm']
def out(k,src,name,agg=True):
    k=k.copy();k['src']=src;k[S+['sp']]=k[S+['sp']].fillna(0)
    n0=len(k);k=k[k.cement.gt(0)&k.water.gt(0)&k.fc_MPa.gt(0)&k.age_d.gt(0)&k.src.notna()]
    if agg:k=k[k.fine_agg.gt(0)&k.coarse_agg.gt(0)]
    k=k[['src','cement']+S+['water','sp','coarse_agg','fine_agg','age_d','fc_MPa']];M=['cement']+S+['water','sp']+(['coarse_agg','fine_agg'] if agg else [])
    k['mix']=k.groupby(M,dropna=False).ngroup();k.to_csv(f'{name}.csv',index=False)
    print(name,n0,'->',len(k),'dong |',k.src.nunique(),'nguon |',k.mix.nunique(),'cap phoi | dong/nguon trung vi',k.groupby('src').size().median(),'| fc',k.fc_MPa.describe()[['mean','std','min','max']].round(1).to_dict(),'| tuoi',k.age_d.value_counts().head(4).to_dict())
ok=c.is_representative&~bad
b=c[ok&(c.deposit_id=='ZENODO_18080351')&c.material_family.isin(['normal','HPC'])];out(b,b.paper_id,'bcc')
p=c[ok&(c.deposit_id=='ZENODO_23438204')];out(p,p.row_source_id,'plants',False)
u=c[c.deposit_id=='MENDELEY_npwgdyy4np_v2'].copy();u['s']=u.sub_source.ffill();u=u[(ok&(c.deposit_id=='MENDELEY_npwgdyy4np_v2')).loc[u.index]];u['age_d']=28;u.loc[:,S+['sp']]=u[S+['sp']].where(u[S+['sp']]>=0,0);out(u,u.s,'unsw')
