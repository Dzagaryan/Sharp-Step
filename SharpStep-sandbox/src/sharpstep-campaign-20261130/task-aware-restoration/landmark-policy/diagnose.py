"""Separate per-point prediction transfer from the coverage of a common causal landmark mask."""
import numpy as np
from policy import HERE,describe,predict,masks
from measure import samples
from experiment import read,save,gray
from analyze import stats
def main():
    assert (HERE/'validation-results.json').is_file()
    model=read(HERE/'patch-calibration.json')['model'];routes=[];raw=[]
    for k in range(41,51):
        v=[]
        for w in (38,98):
            x,truth_error=samples(k,w);labels=predict(model,x)
            risk=truth_error[np.arange(len(labels)),labels]
            direct=float((truth_error[:,0]-risk).mean())
            oracle=float((truth_error[:,0]-truth_error.min(axis=1)).mean())
            with np.load(HERE/'images'/f'{k:02}-{w}.npz') as z:
                photon=z['photon'];guides=z['field'];truth=z['all_truth']
            nearest=[];selected=[];areas={r:[] for r in (5,9,16)}
            for p,g,pts in zip(photon,guides,truth):
                y=gray(p);d,lab,_=masks(y,g,model);ix,iy=np.rint(pts).astype(int).T
                nearest.append(d[iy,ix]);selected.append(lab[iy,ix])
                for r in areas:areas[r].append(float((d<=r).mean()))
            distances=np.stack(nearest);labels=np.stack(selected)
            row=dict(route=k,start=w,points=len(risk),point_predicted_gain=direct,point_oracle_gain=oracle,
                     share_predictor_labels_changed_step=float((labels[1:]!=labels[:-1]).mean()))
            for r in areas:
                row[f'area_radius_{r}']=float(np.mean(areas[r]))
                row[f'pointstep_radius_{r}']=float((distances<=r).mean())
                row[f'whole_track_radius_{r}']=float((distances.max(axis=0)<=r).mean())
            raw.append(row);v.append(row)
        routes.append({m:np.mean([row[m] for row in v]) for m in v[0] if m not in ('route','start','points')})
    out={m:stats([r[m] for r in routes]) for m in routes[0]}
    save(HERE/'transfer-diagnostics.json',dict(summary=out,rows=raw))
    print({m:round(x['mean'],5) for m,x in out.items()})
if __name__=='__main__':main()
