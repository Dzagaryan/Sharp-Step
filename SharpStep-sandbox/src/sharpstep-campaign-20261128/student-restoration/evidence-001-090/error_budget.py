"""Post-opening error budget in a counterfactual that uniformly reduces high-motion MSE."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parent/'compact-confirm'
SECOND=STUDY/'loss-study/independent-90'
def read(p):
    return json.loads(p.read_text())
def main():
    assert read(ROOT/'look-90.json')['decision']=='futility'
    cutoff=read(STUDY/'diagnostics.json')['thresholds']['blur_trail_p75_train_tertile_px']
    sets={m:[] for m in ['candidate','inverse_weighted','deepgyro','rgb']}
    with np.load(HERE/'frame-deltas.npz') as z:
        route_ids=z['ids'].reshape(90,10);frame_ids=z['frames'].reshape(90,10)
        heavy=z['trail'].reshape(90,10)>=cutoff
    for i,r in enumerate(route_ids):
        key=f'{r[0]:03}'
        assert np.all(r==i+1)
        for folder,methods in [(ROOT/'scores',['candidate','deepgyro','rgb']),
                                (SECOND/'rows',['inverse_weighted'])]:
            records=read(folder/f'{key}.json')
            np.testing.assert_array_equal(frame_ids[i],[f['frame'] for f in records])
            for m in methods:sets[m].append([f['methods'][m]['mse'] for f in records])
    arrays={m:np.array(v) for m,v in sets.items()}
    def mean_db(a):
        return np.mean(-10*np.log10(a/255**2))
    def pooled_db(a):
        return mean_db(a.mean(axis=1))
    def snip(a):return [float(a[~heavy].sum()),float(a[heavy].sum())]
    teacher=arrays['deepgyro']
    report={}
    for m in ('candidate','inverse_weighted'):
        model=arrays[m]
        energy=np.asarray(snip(model))
        comp=np.asarray(snip(teacher))
        out=dict(heavy_share_of_all_squared_error=float(energy[1]/energy.sum()),
                 teacher_heavy_share_of_all_squared_error=float(comp[1]/comp.sum()),
                 light_relative_error_energy=float(energy[0]/comp[0]-1),
                 heavy_relative_error_energy=float(energy[1]/comp[1]-1),
                 overall_relative_error_energy=float(energy.sum()/comp.sum()-1))
        for label,criterion in [('mean_frame',mean_db),('mean_route_pooled',pooled_db)]:
            for target in (-.10,0.):
                def err(delta_db):
                    corrected=np.where(heavy,model*10**(-delta_db/10),model)
                    return criterion(corrected)-criterion(teacher)-target
                delta=0. if err(0)>=0 else brentq(err,0,10)
                out[f'{label}_target_{target}']=dict(additional_db_per_heavy_frame=delta,
                                    fractional_heavy_mse_reduction=1-10**(-delta/10))
        report[m]=out
    (HERE/'error-budget.json').write_text(json.dumps(report,indent=1)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()
