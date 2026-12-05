"""World-registered, assigned-frame evaluation. Never enters the physical loop."""
import argparse,json,sys,os
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as track
COHORT=os.environ.get('SHARPSTEP_LIVE_COHORT','cases')
D=json.loads((H/'design.json').read_text())
ASSIGNED=np.array(D['primary_frame_ids']);WINDOWS=ASSIGNED[::12]
read=lambda path:json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def p95(seq):
    # Empirical inverse CDF higher, including missing-frame mass at +infinity.
    v=float(np.sort(seq)[int(np.ceil(.95*len(seq)))-1])
    return v if np.isfinite(v) else None

def timing(case,fr,acts,post):
    with np.load(case/'wall-clock.npz') as z:epoch=float(z['epoch']);ph=z['time_s'];host=z['host_s']
    selected={x['selected']:x for x in acts if x['selected'] is not None}
    m=np.load(case/'vision/motor-rgb.npz')
    assert len(set(m['frame_id']))==len(m['frame_id'])
    for i,rgb in zip(m['frame_id'],m['rgb'],strict=True):np.testing.assert_array_equal(rgb,post[i])
    assert set(m['frame_id'])==set(selected) and len(acts)==124
    released=[i for x in acts for i in x['released']]
    assert len(set(released))==len(released) and set(selected)<=set(released)
    full=[];delivered=[];wait=[];compute=[];close=[];raw=[];postonly=[];prep_spares=[]
    for i in ASSIGNED:
        x=fr[i];c=epoch+x['center_s'];ready=x['ready_host']
        assert i==x['frame'] and x['raw_host']<=x['post_cut_host']<=ready and x['choose_host']<=x['prepare_done']<x['raw_host']
        assert all(h<=x['post_cut_host']-epoch+1e-7 for _,h in x['post_packets'].values())
        assert all(h<=x['choose_host']-epoch+1e-7 for _,h in x['pre_packets'].values())
        assert all(t<=x['lock_s']+.0050001 for t,h in x['pre_packets'].values())
        full.append((ready-c)*1000)
        t=(selected[i]['applied_host']-c)*1000 if i in selected else np.inf
        if i in selected:assert selected[i]['poll_host']>=ready-1e-6 and selected[i]['applied_host']>=selected[i]['poll_host']
        delivered.append(t)
        wait.append((x['post_cut_host']-x['raw_host'])*1000)
        compute.append((ready-x['post_cut_host'])*1000)
        raw.append((x['raw_host']-c)*1000);close.append((x['last_row_end_s']-x['center_s'])*1000)
        postonly.append((ready-x['raw_host'])*1000)
        prep_spares.append((epoch+x['first_row_start_s']-x['prepare_done'])*1000)
    eligible={int(i) for i in ASSIGNED}
    debt=(host-epoch-ph)*1000
    centers=np.interp(np.array([x['center_s'] for x in fr]),ph,host)
    return dict(fps=71/(centers[-1]-centers[0]),period_p95=p95(np.diff(centers)*1000),assigned=len(ASSIGNED),selected=len(eligible&set(selected)),displaced=len((set(released)-set(selected))&eligible),unreleased=len(eligible-set(released)),ready_p95=p95(full),motor_p95=p95(delivered),delivered_only_motor_p95=p95([t for t in delivered if np.isfinite(t)]),wait_p95=p95(wait),compute_p95=p95(compute),raw_p95=p95(raw),last_row_rel_p95=p95(close),raw_to_rgb_p95=p95(postonly),wait_mean=np.mean(wait),timeouts=sum(fr[i]['timeout'] for i in ASSIGNED),ready_33=np.mean(np.array(full)<=1000/30),motor_50=np.mean(np.array(delivered)<=50),rtf=(ph[-1]-ph[0])/(host[-1]-host[0]),tick_debt_p95=p95(debt),terminal_debt=debt[-1],pre_on_time=np.mean(np.array(prep_spares)>=0),pre_slack_median=np.median(prep_spares),exposure_counts={str(ms):sum(fr[i]['exposure_ms']==ms for i in ASSIGNED) for ms in (4,8,12,16)})

def load_one(route,arm):
    case=H/COHORT/f'{route}-{arm}';spec=next(s for s in D['clips'] if s['clip_id']==route)
    e=read(case/'events.json');fr=e['frames']
    with np.load(case/'physics/trajectory.npz') as z:ts=z['time_s'];p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    with np.load(case/'physical-target.npz') as z:assert np.array_equal(ts,z['time_s']);target=z['measured_xyz']
    with np.load(case/'vision/frames.npz') as z:raw=z['raw'];post=z['enhanced'];ss=z['subframe_s'];cs=z['centers_s'];ms=z['ms']
    warp=np.load(case/'vision/warp.npy',mmap_mode='r')
    expected=cs[:,None,None]+(((np.arange(216)+.5)/216-.5)*.012)[None,:,None]+(((np.arange(8)+.5)/8-.5)*.001)[None,None,:]*ms[:,None,None]
    np.testing.assert_allclose(ss,expected,rtol=0,atol=1e-11)
    assert raw.shape==warp.shape==post.shape==(72,216,384,3)
    if arm.startswith('A'):assert all(set(x['pre_packets'])|set(x['post_packets'])<=set(('body','target')) for x in fr)
    means={};tim=timing(case,fr,e['acts'],post)
    rot=Slerp(ts,Rotation.from_quat(q[:,[1,2,3,0]]))(cs).as_matrix()
    pos=np.stack([np.interp(cs,ts,v) for v in p.T],axis=1)
    targets=np.stack([np.interp(cs,ts,v) for v in target.T],axis=1)
    view=track.make_view(D,spec['scene_seed']);view.lens[:2]=D['wide_fx_px']
    sharp=[];depth=[];ids=[];ideal=[]
    for i,(p,r,t) in enumerate(zip(pos,rot,targets,strict=True)):
        track.geometry(D,view,t);view.paint(p,r)
        sharp.append(track.render.to_uint8(view.linear))
        ideal.append(track.render.to_uint8(view.linear*(1000*ms[i]/8/fr[i]['white'])))
        depth.append(view.depth.copy());ids.append(view.ids.copy())
    gray={}
    for name,seq in [('sharp',sharp),('raw',raw),('warp',warp),('post',post)]:
        gray[name]=np.stack([cv2.cvtColor(img,cv2.COLOR_RGB2GRAY) for img in seq])
        if name=='sharp':continue
        scores={}
        for ref_name,ref in [('scene',sharp),('tone',ideal)]:
            vals=[];cro=[]
            for i in ASSIGNED:
                delta=(seq[i].astype('f4')-ref[i])**2
                vals.append(10*np.log10(255**2/np.mean(delta,dtype='f8')))
                cro.append(10*np.log10(255**2/np.mean(delta[8:-8,8:-8],dtype='f8')))
            scores[ref_name+'_full']=np.mean(vals);scores[ref_name+'_crop8']=np.mean(cro)
        means[name]=scores
    return dict(gray=gray,pos=pos,rot=rot,ids=np.stack(ids),depth=np.stack(depth)),dict(photo=means,timing=tim)

def main(route):
    root=H/{'cases':'scores','technical-repeat':'scores-repeat','cadence-diagnostic':'scores-cadence'}[COHORT];root.mkdir(exist_ok=True)
    if not (H/COHORT/f'{route}-A'/'finished.txt').exists():return
    candidates=[a for rid,a in D['assignments'] if rid==route and a!='A' and (H/COHORT/f'{rid}-{a}'/'finished.txt').exists() and not (root/f'{rid}-{a}.json').exists()]
    if not candidates:return
    ref,base=load_one(route,'A')
    landmarks=[track.landmarks(ref,w) for w in WINDOWS]
    ref_tracks=[track.track(ref,w,x,t) for w,(x,t) in zip(WINDOWS,landmarks)]
    for arm in candidates:
        data,desc=load_one(route,arm)
        rows=[]
        for w,(x,t),a in zip(WINDOWS,landmarks,ref_tracks):
            b=track.track(data,w,x,t);common=a['eligible']&b['eligible']
            row=dict(frame=int(w),initial=len(x),common=int(common.sum()),arms={})
            for name,part in [('A',a),(arm,b)]:
                row['arms'][name]={}
                for mode in ('raw','warp','post'):
                    err=part['errors'][mode];alive=part['alive'][mode]
                    row['arms'][name][mode]=dict(epe=None if not common.any() else float(err[common].mean()),retention=None if not common.any() else float(alive[common].mean()),all_epe=float(np.where(part['eligible'],err,2.).mean()) if len(x) else None)
            rows.append(row)
        save(root/f'{route}-{arm}.json',dict(route=route,arm=arm,A=base,comparison=desc,tracks=rows))
        del data
        print(route,arm,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('routes',nargs='*');a=p.parse_args()
    for r in a.routes or [s['clip_id'] for s in D['clips']]:main(r)
