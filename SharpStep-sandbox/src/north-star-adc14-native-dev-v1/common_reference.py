"""Separate counterfactual same-path modality: compare true ADC L/F8 with the old registered causal AGC."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
def read(p):return json.loads(p.read_text())
def iv(vals):
    v=np.array(vals);m=float(v.mean());h=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
    return {'mean':m,'ci':[m-h,m+h],'states':len(v)}
def main():
    adc=RUNS/'north-star-current-adc-dev-v1/equal-scores';agc=RUNS/'north-star-photometric-gain-dev-v1/scores';pairs={};cover=[0,0,0,0]
    for f in sorted(adc.glob('*.json')):
        a=read(f);b=read(agc/f.name);assert a['row']==b['row'];state,_,_,kind=a['row'];metrics={}
        for branch in ['L','F8']:
            for post in ['raw','Photon']:
                tag=branch+'/'+post;old='auto-'+tag;g=[]
                for wo in a['windows']:
                    k=wo['first'];wb=b['windows'][k];assert wo['support']==wb['support']
                    if not wo['support']:continue
                    z,y=wo['scores'][tag],wb['scores'][old]
                    g.append([y[0]-z[0],z[1]-y[1]])
                opt=np.mean(g,axis=0).tolist()
                photo=np.array([u[:2] for u in a['metrics'][tag]])-np.array(b['photo'][old])[:,:2]
                opt.extend(photo.mean(axis=0).tolist());metrics[tag]=opt
        pairs[state,kind]=metrics;cover[0]+=len(a['windows']);cover[1]+=sum(w['support']>0 for w in a['windows']);cover[2]+=sum(w['support'] for w in a['windows']);cover[3]+=len(a['choices'])
    assert len(pairs)==8;abs={}
    for tag in next(iter(pairs.values())):
        z={}
        for i,n in enumerate(['epe','retention','full','crop']):
            vals=[float(np.mean([pairs[(s,kind)][tag][i] for kind in ['go','stop']])) for s in sorted({k[0] for k in pairs})]
            z[n]=iv(vals)
        abs[tag]=z
    (ROOT/'common-reference.json').write_text(json.dumps(dict(coverage=cover,same_path_14_vs_8=abs,paths={'-'.join(k):v for k,v in pairs.items()}),indent=2)+'\n')
if __name__=='__main__':main()
