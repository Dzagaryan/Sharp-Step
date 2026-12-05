"""Independent 3-D projection, surface intersection, causal outputs, camera and action provenance."""
import hashlib,json,sys
from pathlib import Path
import importlib.util
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
D=Path(__file__).resolve().parent;OPT=D.parent;RUNS=OPT.parent;NATIVE=RUNS/'north-star-fusion-native-confirm-v1'
sys.path.insert(0,str(RUNS/'north-star-moving-target-deadline-dev-v1'))
from world import make_view,geometry,render
def mod(label,p):
    s=importlib.util.spec_from_file_location(label,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ab=mod('actuator_abi',NATIVE/'abi.py');physics=mod('first_intersections',RUNS/'north-star-ready-point-prospective-v1/independent/check.py')
ARMS=['ready-lk','ready-affine','ready-fusion'];START=[0,24,48];SCALES={'calibrated':.625,'width192':.5}
def read(p):return json.loads(p.read_text())
def fp(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def write(p,data):p.write_text(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+'\n')
def get_case(route,arm,design,score):
    case=NATIVE/'cases'/(route+'-'+arm);spec=next(c for c in design['clips'] if c['clip_id']==route)
    with np.load(case/'vision/frames.npz') as z:
        raw=z['raw'];post=z['enhanced'];ts=z['centers_s'];ex=z['subframe_s'];ms=z['ms']
    assert np.all(ms==8);np.testing.assert_allclose(ts, (np.arange(72)+.5)/30,rtol=0,atol=1e-8)
    np.testing.assert_allclose(ex,ts[:,None]+.008*((np.arange(24)+.5)/24-.5),rtol=0,atol=1e-8)
    log=read(case/'events.json')
    with np.load(case/'vision/motor-rgb.npz') as z:
        mids=z['frame_id'].tolist();assert z['rgb'].tobytes()==post[mids].tobytes()
    actions=[a for a in log['acts'] if a['selected'] is not None]
    assert [a['selected'] for a in actions]==mids==score['receipts'][arm]
    with np.load(case/'actors.npz') as z:
        n=len(z['time_s']);acts=z['joint_target']
        assert acts.shape==(n,12)
        for a in actions:assert abs(float(z['time_s'][a['tick']])-a['sim'])<1e-9
    with np.load(case/'physics/trajectory.npz') as z:
        physical_t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
        assert np.array_equal(acts,z['joint_target_issued_rad'][0,1:])
    with np.load(case/'physical-target.npz') as z:
        np.testing.assert_array_equal(physical_t,z['time_s']);mxyz=z['measured_xyz']
    for a in actions:
        frame=log['frames'][a['selected']];worker=frame['worker']
        assert frame['ready_host']<=worker['read_start']<=worker['end']<=worker['published']<=a['poll_host']<=a['applied_host']
        assert worker['point']==a['point']
    # Replay the actual single-target consumer from actual stream, including assignment and reacquisition.
    with ab.backend(arm):
        live=ab.point.Consumer(arm!='ready-lk')
        for i,im in enumerate(post):
            got=live.eat(i,im)
            assert got==log['frames'][i]['worker']['point'],(route,arm,i)
    focus=design['wide_fx_px'];center=np.array([design['cx_px'],design['cy_px']]);assert focus==220.8
    camera=np.column_stack([np.interp(ts,physical_t,row) for row in pos.T])
    targets=np.column_stack([np.interp(ts,physical_t,row) for row in mxyz.T])
    rotations=Slerp(physical_t,Rotation.from_quat(q[:,[1,2,3,0]]))(ts)
    view=make_view(design,spec['scene_seed']);view.lens[:2]=focus;sharp=[];depth=[];ids=[]
    for i in range(72):
        geometry(design,view,targets[i]);view.paint(camera[i],rotations[i].as_matrix());sharp.append(render.to_uint8(view.linear));depth.append(view.depth.copy());ids.append(view.ids.copy())
    sharp=np.stack(sharp);depth=np.stack(depth);ids=np.stack(ids)
    sha=score['image_hashes'][arm]
    assert fp(raw)==sha['raw'] and fp(post)==sha['post'] and fp(sharp)==sha['sharp']
    largest=0.
    for mode,im in [('raw',raw),('post',post)]:
        for key,cut in [('full',slice(None)),('crop8',slice(8,-8))]:
            err=(im[:,cut,cut].astype(float)-sharp[:,cut,cut])**2
            psnr=-10*np.log10(err.mean((1,2,3))/255**2)
            residual=np.abs(psnr-score['photo'][arm][mode][key])
            largest=max(largest,float(residual.max()));assert largest<1e-11
    return dict(sharp=sharp,gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in post],rawgray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in raw],
       depth=depth,ids=ids,pos=camera,rot=rotations,moving=targets,receipts=len(mids),psnr_residual=largest)

def causal_replay(gray,query,truth,expected,source,metric_name):
    # Split and poison the future. Compare prefix, and independently test sensitivity
    # to the evaluator's inclusion of other landmark queries derived from future geometry.
    methods={'lk':lambda q: ab.point.PointTracker(gray[0],q,affine=False),
             'affine':lambda q: ab.point.PointTracker(gray[0],q,affine=True),'fusion':lambda q:ab.Interface(gray[0],q)}
    checks=0;max_error=0
    where=np.flatnonzero(source)
    if not len(query):
        for by in expected.values():
            for m in SCALES.values():pass
            assert all(not any(s['kept']) and all(t==2 for t in s['endpoint']) for s in by['scales'].values())
        return 0,0.
    for kind,ctor in methods.items():
        tracker=ctor(query)
        prefix=[];errors=[];oks=[]
        for i in range(1,12):
            xy,ok,_=tracker.advance(gray[i]);prefix.append((xy.copy(),ok.copy()))
            errors.append(np.linalg.norm(xy-truth[i,where],axis=-1));oks.append(ok.copy())
        for key,s in SCALES.items():
            endpoint=np.where(oks[-1],np.minimum(2,errors[-1]*s),2);preds=expected[kind]['scales'][key]
            recomputed=np.full(len(source),2.);recomputed[where]=endpoint
            max_error=max(max_error,float(np.max(abs(np.array(preds['endpoint'])-recomputed))))
            assert max_error<2e-9
            kept=np.zeros(len(source),bool);kept[where]=(np.stack(oks)&(np.stack(errors)*s<=.75)).all(0)
            np.testing.assert_array_equal(preds['kept'],kept);checks+=len(where)
        if kind=='fusion' and metric_name=='post':
            duplicate=ctor(query);extra=ctor(np.concatenate([query[::-1],np.array([[107,123],[101,90]],dtype='f4')]))
            altered=[g if j<=6 else np.bitwise_not(g) for j,g in enumerate(gray)]
            for i in range(1,12):
                x1,v1,_=duplicate.advance(altered[i]);x2,v2,_=extra.advance(gray[i])
                if i<=6:
                    assert x1.tobytes()==prefix[i-1][0].tobytes() and v1.tobytes()==prefix[i-1][1].tobytes()
                assert np.array_equal(x2[:len(query)][::-1],prefix[i-1][0]) and np.array_equal(v2[:len(query)][::-1],prefix[i-1][1])
    return checks,max_error

def run(route):
    cv2.setNumThreads(1);design=read(NATIVE/'design.json');world=read(RUNS/'north-star-collider-scene-dev-v1/design.json')['scene']
    assert len(list((OPT/'scores').glob('*.json')))==13
    score=read(OPT/'scores'/(route+'.json'));cases={a:get_case(route,a,design,score) for a in ARMS}
    f=design['wide_fx_px'];cx,cy=design['cx_px'],design['cy_px'];rows=[]
    for first in START:
        win=next(w for w in score['windows'] if w['first']==first)
        lk=cases['ready-lk'];depth=lk['depth'][first];ids=lk['ids'][first]
        oldmask=((depth>0)&(depth<=1)&np.isfinite(depth)&(ids!=0)&(ids!=3))
        yy,xx=np.indices(depth.shape);oldmask&=(xx>=9)&(xx<375)&(yy>=9)&(yy<207)
        corners=cv2.goodFeaturesToTrack(cv2.cvtColor(lk['sharp'][first],cv2.COLOR_RGB2GRAY),96,.02,6,mask=oldmask.astype('u1')*255)
        uv=np.empty((0,2)) if corners is None else corners[:,0].astype(float);got=np.asarray(win['world_xyz']).reshape(-1,3);assert len(got)==len(uv)
        if len(uv):
            u,v=uv.astype(int).T
            rays=np.column_stack((np.ones(len(u)),(cx-u)/f,(cy-v)/f))
            # The original fitter reverses a float32 normalized pixel offset before
            # multiplying by a float32 raster depth. Metric equivalence is tolerance-tested.
            w=lk['pos'][first]+lk['rot'][first].apply(rays*depth[v,u,None])
            assert np.max(np.linalg.norm(w-got,axis=1))<1e-7
            assert np.array_equal(ids[v,u],win['surface'])
        xyz=got;tags=np.asarray(win['surface'])
        wh={}
        for arm,g in cases.items():
            expected=win['paths'][arm];mask=[];projections=[];max_raster=0.;raycount=0
            for j in range(first,first+12):
                rel=g['rot'][j].inv().apply(xyz-g['pos'][j]);xy=np.array([cx,cy])-f*rel[:,1:]/np.maximum(.1,rel[:,:1]);projections.append(xy)
                ui=np.rint(xy).astype(int)
                fset=physics.planes(world,design,g['moving'][j]);valid=[]
                for pt,dis,tg in zip(ui,rel,tags):
                    x,y=pt;xp,yp=np.clip(x,0,383),np.clip(y,0,215)
                    direction=g['rot'][j].apply([1.,(cx-xp)/f,(cy-yp)/f])
                    hit=physics.first_hit(g['pos'][j],direction,fset);assert hit is not None
                    z,kind=hit[:2]
                    assert kind==g['ids'][j,yp,xp]
                    max_raster=max(max_raster,abs(z-float(g['depth'][j,yp,xp])));assert max_raster<1e-5
                    valid.append(8<=x<376 and 8<=y<208 and dis[0]>.1 and kind==tg and abs(z-dis[0])<=.035+.03*dis[0]);raycount+=1
                mask.append(valid)
            mask=np.asarray(mask,bool).all(0);np.testing.assert_array_equal(mask,expected['visible'])
            tr=np.stack(projections);q=tr[0,mask].astype('f4');sharp=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in g['sharp'][first:first+12]]
            qualifies=np.zeros(len(xyz),bool)
            if mask.any():
                positions=q[:,None];live=np.ones(len(q),bool)
                params=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
                active=live.copy()
                for i in range(1,12):
                    nxt,ok,_=cv2.calcOpticalFlowPyrLK(sharp[i-1],sharp[i],positions,None,**params)
                    back,cons,_=cv2.calcOpticalFlowPyrLK(sharp[i],sharp[i-1],nxt,None,**params)
                    live&=ok.ravel().astype(bool)&cons.ravel().astype(bool)&(np.linalg.norm(back[:,0]-positions[:,0],axis=1)<=1/.625)
                    active&=live&(np.linalg.norm(nxt[:,0]-tr[i,mask].astype('f4'),axis=1)<=.75/.625);positions=nxt
                qualifies[mask]=active
            np.testing.assert_array_equal(qualifies,expected['eligible'])
            maxerr=0;checks=0
            for stream,key in [('raw','rawgray'),('post','gray')]:
                c,e=causal_replay(g[key][first:first+12],q,tr,expected['streams'][stream],mask,stream);maxerr=max(maxerr,e);checks+=c
            wh[arm]=dict(visible=int(mask.sum()),eligible=int(qualifies.sum()),rays=raycount,max_ray_depth_error_m=max_raster,
                    endpoint_items=checks,max_endpoint_error=maxerr)
        rows.append(dict(first=first,initial=len(xyz),paths=wh))
    return dict(route=route,windows=rows,received={a:c['receipts'] for a,c in cases.items()},
                max_rgb_psnr_error_db=max(c['psnr_residual'] for c in cases.values()),actual_motor_tracking_updates=216)
if __name__=='__main__': write(Path(sys.argv[2]),run(sys.argv[1]))
