from analysis import *
CONF=PARENT/'confirm'
def convert(v):
    row={k:v['rgb']['db'][j] for j,k in enumerate(['db','crop'])}
    row['mse']=v['rgb']['mse'][0];row['chroma']=v['chroma_rmse']
    for method,s in v.get('tracks',{}).items():
        row[method+'_epe']=s['all']['epe'];row[method+'_ret']=s['all']['ret']
    return row
def comparison(split):
    val=split=='val';keys=[v['clip_id'] for v in read((SRC if val else CONF)/'design.json')['clips']][30:] if val else [v['clip_id'] for v in read(CONF/'design.json')['clips']]
    sel=read(PARENT/'selection.json');out={}
    for l,ms in LEVELS:
        rows={}
        for key in keys:
            pairs=[]
            for st in (38,98):
                root=read((PARENT/'val' if val else CONF/'scores')/key/(str(st)+'.json'))['results'][str(l)]
                neu=read((HERE/'val' if val else HERE/'confirm-scores')/key/(str(st)+'.json'))['results'][str(l)]
                sup=read(HERE/'additional'/('new-after-capture' if split=='new' else split)/key/(str(st)+'.json'))['results'][str(l)]
                z={k:convert(neu[k]) for k in ('raw','rgb','base')};z.update({k:convert(sup[k]) for k in ('base_refit','detail_planes')})
                for typ in ('dis','gyro'):
                    for rep in ('raw','interpolated'):
                        nm=sel[str(l)]['selected'][typ][rep] if val else typ+'_'+rep
                        z['classical_'+typ+'_'+rep]=convert(root[nm])
                pairs.append(z)
            rows[key]={arm:{k:np.mean([w[arm][k] for w in pairs]) for k in pairs[0][arm]} for arm in pairs[0]}
        contrasts={}
        for can,ref in [('raw','base_refit'),('rgb','base_refit'),('base_refit','base'),('raw','detail_planes'),('rgb','detail_planes'),('raw','classical_dis_raw'),('rgb','classical_dis_raw'),('raw','classical_gyro_raw'),('rgb','classical_gyro_raw'),('raw','classical_dis_interpolated'),('rgb','classical_dis_interpolated')]:
            c={}
            for k in set(rows[keys[0]][can])&set(rows[keys[0]][ref]):
                a=np.array([rows[key][can][k] for key in keys]);b=np.array([rows[key][ref][k] for key in keys])
                if k=='mse':c['pooled_db']=ratio_ci(a,b)
                else:c[k]=ci((b-a) if k=='chroma' or k.endswith('_epe') else (a-b))
            contrasts[can+' vs '+ref]=c
        out[l]=dict(by_route=rows,contrasts=contrasts,mean={m:{k:float(np.mean([r[m][k] for r in rows.values()])) for k in rows[keys[0]][m]} for m in rows[keys[0]]})
    return out
if __name__=='__main__':
    for s,k in [('val',30),('new',90)]:
        src=PARENT/'val' if s=='val' else CONF/'scores';neural=HERE/'val' if s=='val' else HERE/'confirm-scores'
        while any(len(list(p.glob('*/*.json')))<k for p in (src,neural,HERE/'additional'/('new-after-capture' if s=='new' else s))):time.sleep(2.)
        print(s,'ready',flush=True);d=comparison(s);write(HERE/('comparison-'+s+'.json'),d)
