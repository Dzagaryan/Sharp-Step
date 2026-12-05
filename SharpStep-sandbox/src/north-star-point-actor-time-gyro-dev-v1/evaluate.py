import json,sys
from pathlib import Path
import numpy as np
from predict import predictions
H=Path(__file__).resolve().parent;R=H.parent;METHODS=('H','I','G','GI','GC','GCI')
def read(p):return json.loads(p.read_text())
def run(s,rid,arm):
    f=s/'cases'/(rid+'-'+arm);track=read(s/'scores'/(rid+'-'+arm+'.json'));scores=track['rows'];ev=read(f/'events.json');acts=ev['acts'];selected={a['selected']:a for a in acts if a['selected'] is not None}
    with np.load(f/'physics/trajectory.npz') as inp,np.load(f/'wall-clock.npz') as clock,np.load(f/'actors.npz') as actor:
        t=inp['time_s'];host=clock['host_s'];gyro=inp['imu'][0,:,:3];mt=actor['time_s'];mh=np.array([a['applied_host'] for a in acts]);body=actor['body_request']
    rows=[];prev=None
    for ridx,r in enumerate(scores[:60]):
        center=(ridx+.5)/30;a=selected.get(ridx);raw=None;vals={}
        xy=None if a is None or a['point'] is None else a['point']['xy']
        terrain=r['act_truth'] if track['anchor'] and track['anchor']['qualified'] and track['anchor'].get('exact_valid') and r.get('act_analytic_truth') is not None else None
        if xy is not None:
            assert a['point']['id']==ridx and a['point_end']<=a['poll_host']<=a['applied_host'];raw=(t,host,gyro,mt,mh,body,a['poll_host'])
            pred=predictions(xy,prev,center,a['sim'],raw)
            # Truncate all not yet available observations/commands and independently re-execute.
            stm=(t<=a['sim']+1e-12)&(host<=a['poll_host']);sc=(mt<=a['sim']+1e-12)&(mh<a['poll_host'])
            again=predictions(xy,prev,center,a['sim'],(t[stm],host[stm],gyro[stm],mt[sc],mh[sc],body[sc],a['poll_host']))
            assert again==pred
            vals={k:dict(xy=v,err=None if terrain is None else float(np.linalg.norm(np.array(v)-terrain))) for k,v in pred.items()}
        prev=xy
        rows.append(dict(id=ridx,act=None if a is None else a['tick'],source_error=r['center_error_px'],valid_truth=terrain is not None,clock=r['common_ms'],results=vals))
        assert (r['act_error_px'] is None and vals.get('H',{}).get('err') is None) or abs(vals['H']['err']-r['act_error_px'])<1e-9
    out={}
    for m in METHODS:
        err=[r['results'].get(m,{}).get('err') for r in rows]
        out[m]=dict(good=sum(v is not None and v<=1.5 for v in err),timely_at_previous_clock=sum(v is not None and v<=1.5 and r['clock']<=1000/30 for v,r in zip(err,rows)),penalty=float(np.mean([8. if v is None else min(v,8.) for v in err])))
    return dict(rows=rows,stats=out,source_correct=sum(r['source_error'] is not None and r['source_error']<=1.5 for r in rows))
def main(split,folder):
    src=R/('north-star-affine-ready-notify-dev-v1' if split=='calibrate' else 'north-star-ready-point-prospective-v1')
    d=read(src/'design.json');out={};dest=Path(folder);dest.mkdir(exist_ok=True)
    for c in d['clips']:
        if c['repeat']:continue
        rid=c['route'];out[rid]={a:run(src,rid,a) for a in ('ready-affine','ready-lk')}
    (dest/(split+'.json')).write_text(json.dumps(out,allow_nan=False,sort_keys=True)+'\n')
    if split=='calibrate':
        def rank(m):
            v=[r['ready-affine']['stats'][m] for r in out.values()]
            return -sum(x['good'] for x in v),sum(x['penalty'] for x in v),METHODS.index(m)
        choice=dict(sensor=min(METHODS[:4],key=rank),sensor_command=min(METHODS[4:],key=rank))
        (dest/'selection.json').write_text(json.dumps(choice,indent=2)+'\n')
    else:assert (dest/'selection.json').is_file()
if __name__=='__main__':main(*sys.argv[1:])
