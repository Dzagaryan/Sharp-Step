import csv,json
from collections import defaultdict
import numpy as np
from modules import HERE,ARMS,write

def calc(rows,mode,nom='0.0'):
    out={}
    clusters=sorted(set(x[0] for x in rows))
    boot=np.random.default_rng(4117).integers(0,len(clusters),(10000,len(clusters)))
    raw=[x[1]['raw'][mode] for x in rows]
    for arm in ARMS:
        al=[x[1][arm][mode] for x in rows]
        e=np.array([x['errors'][nom] for x in al])
        eb=np.array([x['errors'][nom] for x in raw])
        pair=np.array([x['ok'] and y['ok'] for x,y in zip(al,raw)])
        cb=[];cr=[];cg=[]
        for c in clusters:
            m=np.array([x[0]==c for x in rows]);cb.append(float(np.mean(eb[m]-e[m])))
            cr.append(float(np.mean(e[m])));cg.append(int(np.sum(pair&m)))
        ci=np.quantile(np.array(cb)[boot].mean(axis=1),[.025,.975]).tolist()
        out[arm]=dict(n=len(rows),valid=sum(x['ok'] for x in al),both=int(pair.sum()),mean_deg=float(np.mean(cr)),
            own_median=float(np.median(e)),own_p95=float(np.quantile(e,.95)),
            pair_mean=float(e[pair].mean()) if pair.any() else None,
            pair_gain=float((eb[pair]-e[pair]).mean()) if pair.any() else None,
            gain_equal_clusters=float(np.mean(cb)),ci95=ci,cluster_gains=cb,cluster_both=cg,
            lower_error=int(np.sum(e<eb)),tracks=float(np.mean([x['n'] for x in al])))
    return out

def main():
    select=json.loads((HERE/'selection.json').read_text());l=str(select['light'])
    table={};flat=[]
    for ride in ['calibration','holdout']:
        records=[json.loads(p.read_text()) for p in sorted((HERE/'results'/ride).glob('*.json'))]
        assert len(records)==42
        for dur in [12,37]:
            use=[x for x in records if x['frames']==dur]
            rows=[(x['block'],x['light'][l]) for x in use]
            d={k:calc(rows,k) for k in ['first','strong','same_init','same_final']}
            d['lag_checks']={n:calc(rows,'strong',n) for n in ['-0.005','0.005','inverse']+(['lidar'] if ride=='calibration' else [])}
            d['zero_mean']=float(np.mean([x['zero_deg'] for x in use]))
            d['actual_duration_s']=[min(x['end']-x['start'] for x in use),max(x['end']-x['start'] for x in use)]
            d['rescues']={k:sum(x['light'][l][k]['strong']['ok'] and not x['light'][l][k]['first']['ok'] for x in use) for k in ARMS}
            table[f'{ride}-{dur}']=d
            for x in use:
                for a in ARMS:
                    for mode in ['first','strong','same_init','same_final']:
                        q=x['light'][l][a][mode]
                        flat.append([ride,x['block'],x['window'],dur,a,mode,q['ok'],q['n'],q['errors']['0.0']])
    records=[json.loads(p.read_text()) for p in sorted((HERE/'results/anymal').glob('*/*.json'))]
    assert len(records)==24
    rows=[(v['mission'],v['arms']) for v in records]
    table['anymal']={m:calc(rows,m) for m in ['own','same_init','same_final']}
    table['anymal']['lag_checks']={n:calc(rows,'own',n) for n in ['-0.005','0.005','inverse']}
    table['anymal']['zero_mean']=float(np.mean([x['zero'] for x in records]))
    for x in records:
        for a in ARMS:
            for mode in ['own','same_init','same_final']:
                q=x['arms'][a][mode]
                flat.append([x['mission'],x['j'],None,11,a,mode,q['ok'],q['n'],q['errors']['0.0']])
    with (HERE/'windows.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['mission','block','window','frames','arm','frontend','valid','tracks','error_deg']);w.writerows(flat)
    write(HERE/'summary.json',table)
if __name__=='__main__':main()
