"""Compare every independent physical reference and motor receipt, recheck optical denominators."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;N=HERE.parent/'north-star-wide-adc-phase-live-dev-v1';P=HERE.parent/'north-star-wide-adc-servo-optics-v1'
def read(p):return json.loads(p.read_text())
def verify(out,other):
    cases={};high=0
    for f in sorted((out/'records').glob('*.json')):
        r=read(f);name=f.stem;path=N/'cases'/name;d=read(other/f.name);e=read(path/'events.json')
        assert (r['route'],r['kind'],r['arm'])==(d['rid'],d['kind'],d['arm'])
        data={};peak=0.
        for clk,ks in [('common',('full','crop')),('own',('own_full','own_crop'))]:
            c=r['clocks'][clk]
            for mode,k in zip(['full','crop8'],ks):
                v=np.array([j[k] for j in d['frames']]);difference=np.max(abs(v-c['photo']['post'][mode]));peak=max(peak,float(difference));assert difference<2e-11, (name,clk,mode,difference)
            for w in c['windows']:
                geom=np.array(w['visible'],bool);sh=np.array(w['sharp'],bool);assert (geom>=sh).all() and sum(w['lost'].values())==w['initial']-geom.sum()
                for key in ['raw','post']:
                    if len(sh):
                        err=np.array(w['epe'][key]);assert err.min()>=0 and err.max()<=2
            data[clk]=c['hashes']['sharp']
        with np.load(path/'vision/frames.npz') as v,np.load(path/'actors.npz') as a,np.load(path/'vision/motor-rgb.npz') as m:
            nominal=(np.arange(72)+.5)/30;np.testing.assert_allclose(v['common_centers_s'],nominal,rtol=0,atol=1e-10)
            np.testing.assert_array_equal(m['rgb'],v['enhanced'][m['frame_id']]);np.testing.assert_array_equal(m['frame_id'],r['motor_ids'])
            received=[x for x in e['acts'] if x['selected'] is not None];np.testing.assert_array_equal([x['selected'] for x in received],r['motor_ids'])
            for x in received:
                idx=x['selected'];j=x['tick'];np.testing.assert_allclose(a['time_s'][j],x['sim'],atol=1e-8,rtol=0);assert e['frames'][idx]['ready_host']<=x['applied_host']
        distinct=(data['own']!=data['common'])
        assert distinct==(r['phase_s']!=0)
        cases[name]=dict(relative_reference_changed=distinct,max_delta_independent_perframe_psnr_db=peak,acks=d['receipts'],acquired=72)
        high=max(high,peak)
    return dict(cases=cases,frames=len(cases)*72,max_dB_disagreement=high,acknowledged=sum(x['acks'] for x in cases.values()))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE);a.add_argument('--native-scores',type=Path,default=N/'cases-scores');a.add_argument('--write',type=Path,default=HERE/'verification.json');args=a.parse_args()
    args.write.write_text(json.dumps(verify(args.out,args.native_scores),indent=2)+'\n')
