"""Replay separate native ray/ADC stages and verify selected rows with the scalar full-image renderer."""
import ctypes,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-wide-adc-servo-integration-dev-v1'))
import camera as base
from world import geometry
from live_camera import restore
d=json.loads((H/'design.json').read_text())
def check(route,arm):
    s=next(s for s in d['clips'] if s['clip_id']==route)
    case=H/'cases'/f'{route}-{arm}';ev=json.loads((case/'events.json').read_text())['frames']
    with np.load(case/'physics/trajectory.npz') as z:ts=z['time_s'];pp=z['camera_position_m'][0];qq=z['camera_orientation_wxyz'][0]
    with np.load(case/'physical-target.npz') as z:obj=z['measured_xyz']
    with np.load(case/'vision/frames.npz') as z:raw=z['raw'];enh=z['enhanced'];times=z['subframe_s'];ms=z['ms']
    adc=np.load(case/'vision/adc14.npy',mmap_mode='r');warp=np.load(case/'vision/warp.npy',mmap_mode='r')
    engine=ctypes.CDLL(str(H/'row.so')).rows
    engine.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*7;engine.restype=None
    noise=base.ADC(s['scene_seed'],1000,'serial',pin=False)
    v=base.make_view(d,s['scene_seed']);v.lens[:2]=d['wide_fx_px'];half=np.array(d['size'])/2
    result=[]
    for i in (6,65):
        found=np.abs(ts-ev[i]['closed_native_s']).argmin()
        segment=slice(max(0,found-15),found+1)
        t=ts[segment];u=times[i].ravel()
        p=np.column_stack([np.interp(u,t,vv) for vv in pp[segment].T]);r=Slerp(t,Rotation.from_quat(qq[segment][:,[1,2,3,0]]))(u).as_matrix()
        xyz=np.column_stack([np.interp(u,t,vv) for vv in obj[segment].T])
        boxes=np.broadcast_to(v.boxes,(len(u),3,6)).copy()
        boxes[:,0,:3]=xyz-half;boxes[:,0,3:]=xyz+half
        linear=np.zeros((216,384,3),'f8')
        base_arrays=[np.ascontiguousarray(vv) for vv in (v.lens,p,r,v.bounds,boxes,v.atlas,linear)]
        engine(0,216,216,384,8,v.atlas.shape[1],*(vv.ctypes.data for vv in base_arrays))
        linear/=8.
        assert base.digest(linear)==ev[i]['linear_sha'],(route,arm,i,'radiance hash')
        maxerr=0.
        for y in (0,47,105,159,215):
            samples=[]
            for j in range(8):
                k=y*8+j;geometry(d,v,xyz[k]);v.paint(p[k],r[k]);samples.append(v.linear[y].copy())
            diff=linear[y]-np.mean(samples,axis=0,dtype='f8')
            maxerr=max(maxerr,float(abs(diff).max()))
        assert maxerr<.000015,(route,arm,i,maxerr)
        noise.prepare(i,int(ms[i]));img=noise.capture(linear,i,int(ms[i]),1000*ms[i]/8.)
        assert np.array_equal(adc[i],noise.adc_cache[i]) and np.array_equal(raw[i],img)
        w,post=restore(img,np.asarray(ev[i]['post_twist']),v.lens,ms[i],noise.whites[i],.012)
        assert np.array_equal(w,warp[i]) and np.array_equal(post,enh[i])
        result.append(dict(id=i,scalar_rows_max_abs_radiance=maxerr,radiance_sha=ev[i]['linear_sha'],matched=['adc14','raw','warp','post']))
    noise.close()
    return result
if __name__=='__main__':
    rows={}
    for r,a in d['assignments']:
        if not (H/'cases'/f'{r}-{a}'/'finished.txt').is_file():continue
        rows[f'{r}-{a}']=check(r,a)
    (H/'pixel-audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(len(rows))
