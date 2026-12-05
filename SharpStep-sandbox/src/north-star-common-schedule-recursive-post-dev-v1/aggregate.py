from pathlib import Path
from itertools import product
import json,argparse
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
def stat(v):
    a=np.array(list(v.values()));assert len(a)==3
    mu=float(a.mean());rad=float(t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3))
    return dict(mean=mu,interval=[mu-rad,mu+rad],families=v)
def summarize(src):
    rows=[rd(p) for p in sorted(src.glob('*.json'))];assert len(rows)==9
    families={z['family']:[r for r in rows if r['family']==z['family']] for z in rows};out={}
    for group in ('all','board'):
        modes={};pairs={};gates={}
        for m in rows[0]['methods']:
            x={}
            for k in ('epe','retention','full','crop8','panel_psnr'):
                def measure(r):
                    v=r['methods'][m]['metrics'];return v[group][k] if k in ('epe','retention') else v[k]
                x[k]=stat({f:float(np.mean([measure(r) for r in vs])) for f,vs in families.items()})
            modes[m]=x
        for a,b in product(modes,modes):
            if a==b:continue
            p=a+' vs '+b;v={}
            for k in modes[a]:
                sa=modes[a][k]['families'];sb=modes[b][k]['families'];s=-1 if k=='epe' else 1
                v[k]=stat({f:s*(sa[f]-sb[f]) for f in families})
            pairs[p]=v;checks={k:(v[k]['mean']>=lim,v[k]['interval'][0]>=lim) for k,lim in [('epe',.020),('retention',-.03),('full',-.10),('crop8',-.10)]}
            gates[p]=dict(checks={k:list(map(bool,c)) for k,c in checks.items()},point=all(y[0] for y in checks.values()),lower=all(y[1] for y in checks.values()))
        inter={}
        for tag,b in product(('T68','T94'),('S','F8')):
            inter[tag+' vs '+b]={}
            for k in modes['S_rec']:
                a=pairs[tag+'_rec vs '+b+'_rec'][k]['families'];d=pairs[tag+'_photon vs '+b+'_photon'][k]['families']
                inter[tag+' vs '+b][k]=stat({f:a[f]-d[f] for f in families})
        joint={}
        for tag in ('T68','T94'):
            for groupname,refs in [('matched',['F8_raw','F8_rec','S_rec']),('inclusive',['F8_raw','F8_rec','S_rec','F8_photon','S_photon'])]:
                pp=[gates[tag+'_rec vs '+b] for b in refs];joint[tag+'_'+groupname]=dict(point=all(v['point'] for v in pp),lower=all(v['lower'] for v in pp),baselines=refs)
        out[group]=dict(methods=modes,contrasts=pairs,gates=gates,joint=joint,interaction=inter)
    return out
def clocks(src):
    rows=[rd(p) for p in sorted(src.glob('*.json'))];assert len(rows)==9;out={}
    for mode in rows[0]:
        vs=[d for r in rows for d in r[mode] if d['frame']>=48];assert len(vs)==108
        out[mode]={}
        for key in ('processing_ms','queue_ms'):
            x=[r[key] for r in vs];out[mode][key]=dict(p50=np.median(x),p95=np.percentile(x,95),maximum=np.max(x))
        out[mode]['finished_within_1frame_of_logical_raw']=sum((r['hypothetical_ack']-r['release']<=1/30) for r in vs)
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('src',type=Path);a.add_argument('output',type=Path);a.add_argument('--timing',type=Path);v=a.parse_args();save(v.output,summarize(v.src))
    if v.timing:save(D/'timing.json',clocks(v.timing))
