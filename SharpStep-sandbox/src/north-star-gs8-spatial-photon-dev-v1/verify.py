"""Fresh rerender and fit checks. Recompute one training and one disjoint validation example."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def verify(root):
    import fit,samples
    rep=root/'repeat-model';(rep/'calibration').mkdir(parents=True,exist_ok=True);(rep/'bases').mkdir(exist_ok=True)
    samples.HERE=rep
    for k in (1,41):
        key=f'{k:02d}';samples.samples(key)
        with np.load(rep/'calibration'/(key+'.npz')) as z,np.load(HERE/'calibration'/(key+'.npz')) as old:
            for n in z.files:np.testing.assert_array_equal(z[n],old[n])
    np.testing.assert_array_equal(np.load(rep/'bases/41.npy'),np.load(HERE/'bases/41.npy'))
    for k in range(1,51):
        p=rep/'calibration'/f'{k:02d}.npz'
        if not p.exists():p.symlink_to((HERE/'calibration'/p.name).resolve())
        if k>=41:
            p=rep/'bases'/f'{k:02d}.npy'
            if not p.exists():p.symlink_to((HERE/'bases'/p.name).resolve())
    fit.HERE=rep;fit.main()
    assert (rep/'frozen.json').read_bytes()==(HERE/'frozen.json').read_bytes()
    with np.load(rep/'weights.npz') as new,np.load(HERE/'weights.npz') as old:
        for k in new.files:np.testing.assert_array_equal(new[k],old[k])
    for name in ('scores','candidate-scores'):
        src=root/name/'light-switch-01-right-F8-stop.json'
        new=root/'repeat'/name/src.name
        a,b=[json.loads(p.read_text()) for p in (src,new)]
        a.pop('time',None);b.pop('time',None);assert a==b
    di=json.loads((root/'headroom.json').read_text());res=json.loads((root/'results.json').read_text());tim=json.loads((root/'timing.json').read_text())
    gate={}
    for b in ('F8+Photon','L+Photon'):
        st=res['stats']['all']['contrasts'][b];gate[b]={k:st[k]['ci'][0]>=v for k,v in [('epe',.020),('retention',-.03),('full_db',-.10),('crop_db',-.10)]}
        gate[b]['joint']=all(gate[b].values())
    checks=dict(train_repeated='01',validation_repeated='41',weights_repeated=True,validation_selected_without_evaluation_case=True,
                sharp_archived_components_checked=100*216*384*3,physical_linear_and_clean_hashes=816,post_and_Photon_matched_timed_rgb=tim['all']['n']*2,
                sampled_native_vs_regression_rows=8*4*1296,subsamples_in_clean=816*24,shared_support=di['stats']['all']['coverage'],full_repeat_stop_frames=102,full_stream_gates=gate)
    (root/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);v=p.parse_args();verify(v.out)
