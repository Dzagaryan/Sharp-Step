from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    files=sorted((HERE/'val').glob('*/*.json'));assert len(files)==30
    rows=[json.loads(p.read_text()) for p in files];out={}
    for l in ('50','200','1000'):
        names=sorted(rows[0]['results'][l]);unit=sorted({r['route'] for r in rows})
        assert len(unit)==15
        values={m:np.array([np.mean([r['results'][l][m]['rgb']['db'][0] for r in rows if r['route']==k]) for k in unit]) for m in names}
        selected={}
        for arm in ('dis','gyro','oracle'):
            selected[arm]={}
            for data,prefixes in [('raw',('samples','samples_past')),('interpolated',('interpolated',))]:
                accepted=[m for m in names if m.startswith(arm+'/') and m.split('/')[1] in prefixes]
                selected[arm][data]=max(accepted,key=lambda m:values[m].mean())
        best=selected['gyro']['raw'];delta=values[best]-values['base']
        idx=np.random.default_rng(63284).integers(15,size=(12000,15))
        out[l]=dict(selected=selected,base=values['base'].mean(),primary=best,mean_gain=delta.mean(),ci=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),wins=int((delta>0).sum()),
            all_means={m:a.mean() for m,a in values.items()})
    target=HERE/'selection.json';txt=json.dumps(out,indent=1)+'\n'
    assert not target.exists() or txt==target.read_text();target.write_text(txt)
if __name__=='__main__':main()
