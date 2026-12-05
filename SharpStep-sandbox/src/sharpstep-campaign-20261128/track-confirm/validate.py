"""Cross-check overlapping images and policies against a separately evaluated RGB study."""
from pathlib import Path
import json
import numpy as np
from build_stream import HERE,RGB,SPECS
from score import psnr


def main():
    total=0
    for spec in SPECS:
        c=spec['clip_id']
        affected=json.loads((RGB/'clearance-repair/affected.json').read_text())
        source=RGB/'clearance-repair' if c in affected else RGB
        records=json.loads((source/'scores'/f'{c}.json').read_text())
        scores={(r['i'],r['noisy']):r for r in records}
        with np.load(HERE/'observations'/f'{c}.npz') as z:
            indices=z['frame_ids']
            truth=z['sharp']
        with np.load(HERE/'outputs'/f'{c}.npz') as z:
            ids=z['frame_ids']
            common=np.intersect1d(ids,[r['i'] for r in records])
            assert len(common)>0
            for key,tag,n in [('clean_c','c',False),('clean_s4','s_gate4',False),('clean_blind','blind',False),
                              ('noisy_c','c_aware',True),('noisy_s4','s_aware_gate4',True),
                              ('noisy_blind','blind_aware',True),('photon','photon',True)]:
                stream=z[key]
                for i in common:
                    d=stream[np.flatnonzero(ids==i)[0]].astype('f8')-truth[np.flatnonzero(indices==i)[0]]
                    sse=float(np.square(d).sum())
                    reference=scores[i,n]['metrics'][tag]
                    assert sse==reference['sse'] and abs(psnr(sse,d.size)-reference['psnr'])<1e-12
                    total+=1
        row=json.loads((HERE/'tracks'/f'{c}.json').read_text())
        for w in row['windows']:
            if w['visible']:
                estimate=HERE/'trajectories'/f'{c}-{w["start"]}.npz'
                with np.load(estimate) as uv:
                    assert all(uv[k].shape==(12,w['visible'],2) for k in uv.files)
    d=dict(verified_overlap_frame_methods=total,starts=len(SPECS),validated_saved_coordinates=True)
    (HERE/'audit.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)


if __name__=='__main__':
    main()
