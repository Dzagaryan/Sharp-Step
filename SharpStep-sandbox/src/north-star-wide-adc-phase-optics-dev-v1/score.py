"""Same fixed universe and denominator for two phases and two reference clocks."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
CLOCKS=('common','own')
MODES=('raw','post')

def read(p):return json.loads(p.read_text())
def mean(x):return float(np.mean(x)) if len(x) else None

def make(cases):
    out=[]
    for index in range(6):
        window={arm:{c:case['clocks'][c]['windows'][index] for c in CLOCKS} for arm,case in cases.items()}
        flat=[w for d in window.values() for w in d.values()]
        assert len(set(w['world_hash'] for w in flat))==len(set(w['initial'] for w in flat))==1
        initial=flat[0]['initial']
        common=np.logical_and.reduce([np.asarray(w['sharp'],bool) for w in flat]);geometric=np.logical_and.reduce([np.asarray(w['visible'],bool) for w in flat])
        stats={}
        for arm,d in window.items():
            stats[arm]={}
            for clock,w in d.items():
                include=np.array(w['sharp'],bool)
                if clock=='common':include&=np.array(d['own']['sharp'],bool)
                scores={}
                for mode in MODES:
                    error=np.array(w['epe'][mode],float);alive=np.array(w['retention'][mode],bool)
                    scores[mode]=dict(epe=mean(error[common]),retention=mean(alive[common]),all_epe=mean(np.where(include,error,2.)),all_retention=mean(include&alive))
                stats[arm][clock]=dict(scores=scores,own_source_visible=int(sum(w['visible'])),own_reference=int(sum(w['sharp'])),geometry_loss=w['lost'])
        out.append(dict(first=12*index,initial=initial,joint_geometry=int(geometric.sum()),joint_sharp=int(common.sum()),arms=stats))
    result={'windows':out,'photo':{},'actual_motor':{},'ideal_shift':{},'target_transition':{}}
    for arm,case in cases.items():
        result['actual_motor'][arm]=case['motor_ids']
        result['photo'][arm]={k:{m:{f:{'all72':mean(v),'first60':mean(v[:60])} for f,v in area.items()} for m,area in case['clocks'][k]['photo'].items()} for k in CLOCKS}
        mse=case['clocks']['common']['ideal_own_to_common_mse']
        result['ideal_shift'][arm]=dict(scene_mse_all72=mean(mse),scene_mse_first60=mean(mse[:60]),nonidentical_centers=int(np.count_nonzero(mse)))
        idx=[i for i,(a,b) in enumerate(zip(case['clocks']['own']['colors'],case['clocks']['common']['colors'],strict=True)) if a!=b]
        result['target_transition'][arm]=dict(different_material_frames=idx,areas_own=[case['clocks']['own']['target_area'][i] for i in idx],areas_common=[case['clocks']['common']['target_area'][i] for i in idx])
    for stage,rows in [('primary',out[:5]),('tail',out[5:])]:
        sm={}
        for arm in cases:
            sm[arm]={}
            for clock in CLOCKS:
                sm[arm][clock]={}
                for mode in MODES:
                    sm[arm][clock][mode]={}
                    for key,weight in [('epe','joint_sharp'),('retention','joint_sharp'),('all_epe','initial'),('all_retention','initial')]:
                        x=[(w['arms'][arm][clock]['scores'][mode][key],w[weight]) for w in rows if w[weight]]
                        sm[arm][clock][mode][key]=dict(window_mean=mean([v for v,_ in x]),point_mean=float(np.average([v for v,_ in x],weights=[n for _,n in x])) if x else None)
        result[stage]=dict(primary_windows=len(rows),supported_windows=sum(w['joint_sharp']>0 for w in rows),initial=sum(w['initial'] for w in rows),
                     common_geometry=sum(w['joint_geometry'] for w in rows),common_sharp=sum(w['joint_sharp'] for w in rows),arms=sm)
    return result

def one_case(data,route,kind,arms):
    cases={a:read(data/f'{route}-{kind}-{a}.json') for a in arms}
    return dict(route=route,kind=kind,**make(cases))

def main(out,pilot):
    if pilot:
        v=one_case(out/'records','anticipate-01','red',['S0','S7']);(out/'pilot.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');return
    grid={}
    for r in ['anticipate-01','anticipate-04']:
        for k in ['red','green']:
            name=r+'-'+k;grid[name]={}
            for tag in ['S','C','L']:grid[name][tag]=one_case(out/'records',r,k,[tag+'0',tag+'7'])
            grid[name]['all']=one_case(out/'records',r,k,['S0','S7','C0','C7','L0','L7'])
    (out/'grid.json').write_text(json.dumps(grid,separators=(',',':'),allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();main(a.out,a.pilot)
