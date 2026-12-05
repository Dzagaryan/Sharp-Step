"""Paired standard and supplemental direct-gyro B/V contrasts."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"four-stage-rates-optics-v1"
sys.path.insert(0,str(BASE))
from summary import interval,route_row

LIMITS={'time_gain_ms':5.,'full_db':-.10,'crop8_db':-.10,'retention_pp':-3.,'epe_excess':.020}
METRICS={"full_db":"psnr_full","crop8_db":"crop8_full","retention_pp":"full_ret","epe_excess":"full_epe","time_gain_ms":"t95","wait_gain_ms":"wait_p95"}
def paired(b,v):
    out={}
    for metric,key in METRICS.items():
        direction=-1 if metric in ("time_gain_ms","wait_gain_ms") else 1
        out[metric]=interval([direction*(x[key]-y[key]) for x,y in zip(b,v,strict=True)])
    return out


def clock_pair(tag,folder):
    files=[folder/f"{i}_{tag}.json" for i in range(51,61)]
    if not all(p.exists() for p in files):return None
    groups={'B':[],'V':[]}
    for file in files:
        data=json.loads(file.read_text())["rows"]
        for mode in 'BV':
            groups[mode].append(float(np.percentile(np.array(data[mode])[:,-1],95)))
    return dict(B=interval(groups["B"]),V=interval(groups["V"]),gain=interval(np.array(groups["V"])-groups["B"]))


def one(tag,scores):
    bs,vs=[],[]
    for r in range(51,61):
        p=scores/str(r)
        bpath,vpath=[p/(m+"_"+tag+".json") for m in 'BV']
        br,vr=[json.loads(f.read_text()) for f in (bpath,vpath)]
        assert br['profile']==vr['profile'] and br['adaptive']==vr['adaptive']
        b,v=map(np.asarray,(br['frames'],vr['frames']))
        bc=br['frame_columns'];vc=vr['frame_columns'];assert bc==vc
        for k in ('frame','exposure_ms','psnr_raw','crop8_raw'):
            np.testing.assert_array_equal(b[:,bc.index(k)],v[:,vc.index(k)])
        for bg,vg in zip(br['windows'],vr['windows'],strict=True):
            assert bg['first']==vg['first'] and bg['raw']==vg['raw'] and bg['full']['n']==vg['full']['n']
        bs.append(route_row(bpath));vs.append(route_row(vpath))
    assert [r['n'] for r in bs]==[0,2,79,69,6,0,56,8,0,0]
    deltas=paired(bs,vs)
    quality_ok=all(deltas[k]['lo']>=LIMITS[k] for k in ('full_db','crop8_db','retention_pp')) and deltas['epe_excess']['hi']<=LIMITS['epe_excess']
    speed_ok=deltas['time_gain_ms']['lo']>=LIMITS['time_gain_ms']
    return dict(delta=deltas,quality_pass=quality_ok,time_pass=speed_ok,pass_both=quality_ok and speed_ok,
                fresh_rate_V=1-sum(r['timeouts'] for r in vs)/sum(r['frames'] for r in vs),
                n_full=sum(r['frames'] for r in bs),short=sum(r['short'] for r in bs),supported=sum(r['n']>0 for r in bs))


def analyze(scores,secondary=False):
    tags=[p.stem[2:] for p in sorted((scores/'51').glob('B_*.json'))]
    results={k:one(k,scores) for k in tags}
    for key,item in results.items():
        if secondary:continue
        for label,folder in (("previous_clock",BASE/"timing"),("dedicated_clock",HERE/"clock")):
            pair=clock_pair(key,folder)
            if pair:
                item[label]=pair
                item[label+"_joint_pass"]=item['quality_pass'] and pair['gain']['lo']>=5.
    return results


def main():
    r=analyze(BASE/'scores');g=analyze(BASE/'gyro-control'/'scores',True)
    assert len(r)==72 and len(g)==16  # eight sensor profiles, two exposure policies
    all_rows=[]
    for name,source in (('primary',r),('gyro_control',g)):
        for k,v in source.items():
            row=dict(estimator=name,profile=k,quality_pass=v['quality_pass'],time_pass=v['time_pass'],joint=v['pass_both'],fraction_fresh_at_V=v['fresh_rate_V'])
            for metric,values in v['delta'].items():
                for stat in ('mean','lo','hi'):row[metric+"_"+stat]=values[stat]
            for label in ('previous_clock','dedicated_clock'):
                for stat in ('mean','lo','hi'):row[label+'_ms_'+stat]=v.get(label,{}).get('gain',{}).get(stat)
            all_rows.append(row)
    with (HERE/"comparisons.csv").open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)
    (HERE/"results.json").write_text(json.dumps(dict(primary=r,gyro_control=g,limits=LIMITS),indent=2)+"\n")
    for key,rows in (('primary',r),('gyro',g)):
        for policy in ('adaptive','fixed'):
            subset=[v for k,v in rows.items() if k.startswith(policy)]
            print(key,policy,len(subset),{m:sum(v[m] for v in subset) for m in ('quality_pass','time_pass','pass_both')})
            print('passing',[k for k,v in rows.items() if k.startswith(policy) and v['pass_both']])

if __name__=='__main__':main()
