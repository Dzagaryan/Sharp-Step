from mount import *
from development import savecsv
from collections import defaultdict
from scipy.stats import t as student
def groups(rows,keys,fields):
    # Every family has 3 branches, each with the same four scheduled exposure centers.
    levels=defaultdict(lambda:defaultdict(list))
    for r in rows:levels[tuple(r[k] for k in keys)][r['family']].append(r)
    means={}
    for token,families in levels.items():
        means[token]={fam:{f:float(np.mean([r[f] for r in members])) for f in fields} for fam,members in families.items()}
    tab=[]
    for token,rr in means.items():tab.append(dict(**dict(zip(keys,token)),**{f:float(np.mean([v[f] for v in rr.values()])) for f in fields}))
    return means,tab
def ci(arr):
    a=np.array(arr);m=a.mean();e=student.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a));return m,m-e,m+e,int((a>0).sum())
def summarize():
    diags=[read(p) for p in (HERE/'diagnostics').glob('*.json')];assert len(diags)==27
    rows={name:[dict(**v,family=d['family']) for d in diags for v in d[name]] for name in ['physics','plate','caps','pred']}
    fields=['rms','mtf','mtf2','crop','inner','supported']
    phys,base=groups(rows['physics'],['scenario','label'],fields)
    plate,tab=groups(rows['plate'],['depth','label'],fields)
    _,caps=groups(rows['caps'],['scenario','label'],[k for k in diags[0]['caps'][0] if k not in ('label','scenario')])
    _,pr=groups(rows['pred'],['phase','what'],['yaw','pitch','roll'])
    changes=[]
    for (scenario,label),val in phys.items():
        b=phys[scenario,'feedback']
        gain=ci([b[k]['rms']-v['rms'] for k,v in val.items()])
        changes.append(dict(scenario=scenario,label=label,gain=gain[0],lo=gain[1],hi=gain[2],favorable=gain[3]))
    specificity=[]
    for (depth,label),v in plate.items():
        if label!='learned1':continue
        for other in ['feedback','wrong1','wrong2','truth_rate_same_plant']:
            b=plate[depth,other];g=ci([b[k]['rms']-val['rms'] for k,val in v.items()])
            specificity.append(dict(depth=depth,comparison=other+'-learned1',gain=g[0],lo=g[1],hi=g[2],favorable=g[3]))
    info=[]
    for r in tab:
        label=r['label'];seconds=8 if label=='fixed_GS8' else 20;reads=4 if label=='burst4x5' else 1
        for photons in [25.,100.,1000.]:
            n=photons*seconds/20;nr=3.0
            rel=r['mtf2']*(n*n/(n+reads*nr**2))/(photons**2/(photons+nr**2))
            info.append(dict(depth=r['depth'],label=label,photons_per_20ms_midgray=photons,relative_fisher_info=rel))
    charts=[read(p) for p in (HERE/'chart').glob('*.json')];assert len(charts)==27
    out=[]
    for z in charts:
        for r in z['rows']:
            out.append(dict(family=z['family'],**r,db=float(-10*np.log10(max(r['mse'],1e-20))),expected_db=float(-10*np.log10(r['noise_mse']))))
    cr,tt=groups(out,['depth','label'],['mse','noise_mse','db','expected_db','n'])
    cwin=[]
    for (dep,l),m in cr.items():
        basec=cr[dep,'feedback'];f=ci([v['expected_db']-basec[k]['expected_db'] for k,v in m.items()])
        cwin.append(dict(depth=dep,label=l,expected_db_gain=f[0],lo=f[1],hi=f[2],favorable=f[3]))
    for name,val in [('mechanical.csv',base),('limits.csv',caps),('sensitivity.csv',changes),('optics.csv',tab),
                     ('specificity.csv',specificity),('forecast-rate.csv',pr),('ideal-digital.csv',info),('chart.csv',tt),('chart-effects.csv',cwin)]:
        savecsv(HERE/name,val)
if __name__=='__main__':summarize()
