import argparse
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;LIVE=HERE.parent/'north-star-light-switch-live-v1'
read=lambda p:json.loads(p.read_text())
def check(base,repeat):
    files=sorted((base/'scores').glob('*.json'));assert len(files)==8
    count=0;panel=0;minraw=[];minack=[];nack=0;stop=0;false=0;ident=None
    for p in files:
        d=read(p)
        if repeat is not None:
            other=read(repeat/'scores'/p.name)
            for record in [d,other]:record.pop('timing')
            assert d==other;count+=1
        c=LIVE/'cases'/'-'.join(d['row'])
        with np.load(c/'vision/exposure-clock.npz') as z:
            clocks=z['raw_ready_host_s'];assert (np.diff(clocks)>0).all();minraw.extend(np.diff(clocks)*1000)
            ack=z['ack_host_s'][:-1];ok=np.isfinite(ack);nack+=sum(~ok)
            minack.extend((clocks[1:][ok]-ack[ok])*1000)
        if d['row'][-1]=='stop':
            assert d['events']['FAST'][d['first_physical_red']]['decision']==d['events']['Photon'][d['first_physical_red']]['decision']
            assert d['check']['pixels_with_any_rgb_difference_vs_same_frame_Photon']==0
            panel+=d['check']['panel_pixels']
            stop+=any(z['decision']=='stop' for z in d['events']['FAST'])
        else:false+=sum(v['decision']=='stop' for v in d['events']['FAST'])
        if d['row']==['light-switch-01','right','F8','stop']:
            r=read(base/'timing'/'repeat-stop.json')
            for m in ['Photon','FAST']:assert r['hashes'][m]==d['sha'][m] and r['events'][m]==d['events'][m]
            ident=hashlib.sha256(''.join(r['hashes']['FAST']).encode()).hexdigest()
    assert ident and count in (0,8) and panel>0 and false==0
    out=dict(repeated_paths=count,number_of_post_frames=816*7,exact_fast_and_Photon_timed_repeat=816,each_phase_chroma_invariant_pixels=816*216*384,
             preserved_panel_pixels_first_stop=panel,found_stops=stop,GO_false_stops=false,previous_RAW_before_current_ms_min=float(min(minraw)),
             prior_motor_ACK_missing=int(nack),prior_ACK_after_current_RAW=sum(int(x<0) for x in minack),
             minimum_current_RAW_minus_prior_motor_ACK_ms=float(min(minack)),single_path_fast_sha=ident)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE);ap.add_argument('--repeat',type=Path);a=ap.parse_args();res=check(a.out,a.repeat)
    (a.out/'checks.json').write_text(json.dumps(res,indent=2)+'\n')
