"""First-frame assignment and world intersection, without importing the robot's evaluator."""
import hashlib,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

D=Path(__file__).resolve().parent
H=D.parent
SCENE=H.parent/'north-star-collider-scene-dev-v1/design.json'

def read(p):
    return json.loads(p.read_text())

def hashbytes(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def assign(im):
    assert im.shape==(216,384,3) and im.dtype==np.uint8
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    chroma=np.ptp(im.astype(np.int16),axis=2)
    ok=cv2.erode((chroma<=28).astype('u1'),np.ones((9,9),'u1'))
    mask=np.zeros_like(ok);mask[55:160,142:326]=255*ok[55:160,142:326]
    corners=cv2.goodFeaturesToTrack(gray,80,.045,6,mask=mask,blockSize=5)
    if corners is None:return None
    q=corners.reshape(-1,2).astype(float)
    dist=((q-np.array([238.3,107.5]))**2).sum(axis=1)
    return q[np.lexsort((q[:,0],q[:,1],dist))[0]]

def planes(scene,d,moving):
    """Enumerate finite surfaces, including the outer floor/ceiling/walls."""
    out=[]
    def surfaces(lo,hi,get):
        lo=np.array(lo);hi=np.array(hi)
        for axis in range(3):
            for sign,coord in ((-1,lo[axis]),(1,hi[axis])):
                kind,name=get(axis,sign)
                out.append((int(kind),name,axis,float(coord),lo,hi))
    boxlabels={(2,-1):(1,'floor'),(0,1):(2,'far_wall'),(0,-1):(6,'back_wall'),
               (1,1):(6,'left_wall'),(1,-1):(6,'right_wall'),(2,1):(6,'ceiling')}
    surfaces(scene['bounds_min_m'],scene['bounds_max_m'],lambda a,s:boxlabels[a,s])
    for obj in scene['objects']:
        lo,hi=obj['min_m'],obj['max_m'];kind=obj['id'];name=obj['name']
        if kind==3:
            size=np.array(d['size'])/2;lo=moving-size;hi=moving+size;name='moving_target'
        surfaces(lo,hi,lambda _,__,k=kind,n=name:(k,n))
    return out

def first_hit(origin,direction,faces):
    hits=[]
    for kind,name,axis,constant,lo,hi in faces:
        if abs(direction[axis])<1e-14:continue
        t=(constant-origin[axis])/direction[axis]
        if t<=0:continue
        pt=origin+t*direction
        if np.all(pt>=lo-1e-10) and np.all(pt<=hi+1e-10):
            hits.append((float(t),kind,name,axis,constant,pt))
    if not hits:return None
    return min(hits,key=lambda a:a[0])

def verify_case(case,d,scene):
    events=read(case/'events.json')
    assigned=next((f for f in events['frames'] if f['worker']['point']['mode']=='assigned'),None)
    if assigned is None:return dict(assigned=False)
    row=assigned['worker'];i=assigned['frame'];xy=np.array(row['point']['xy'],float)
    with np.load(case/'vision/frames.npz') as z:
        center=float(z['centers_s'][i]); frames=z['enhanced'][:i+1]
    assert abs(assigned['center_s']-center)<1e-9
    for j,img in enumerate(frames):
        actual=assign(img)
        if j<i:assert actual is None
        else:np.testing.assert_array_equal(actual,xy)
    assert assigned['ready_host']<=row['read_start']<=row['end']<=row['published']
    a=next((a for a in events['acts'] if a['selected']==i),None)
    result=dict(assigned=True,frame=i,center_s=center,xy=xy.tolist(),camera_rgb_sha=hashbytes(frames[i]),motor_ack=a is not None)
    if a is not None:
        assert a['point']==row['point'] and row['published']<=a['poll_host']<=a['applied_host']
        with np.load(case/'vision/motor-rgb.npz') as z:
            matches=np.flatnonzero(z['frame_id']==i);assert len(matches)==1
            received=z['rgb'][matches[0]]
        assert frames[i].tobytes()==received.tobytes()
        result.update(motor_rgb_sha=hashbytes(received),tick=a['tick'])
    with np.load(case/'physics/trajectory.npz') as z:
        ts=z['time_s'];p=np.array([np.interp(center,ts,v) for v in z['camera_position_m'][0].T])
        rot=Slerp(ts,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))(center)
    with np.load(case/'physical-target.npz') as z:
        m=np.array([np.interp(center,z['time_s'],v) for v in z['measured_xyz'].T])
    faces=planes(scene,d,m)
    hits=[]
    for dy in [-2,-1,0,1,2]:
        for dx in [-2,-1,0,1,2]:
            direction=rot.apply([1.,(d['cx_px']-xy[0]-dx)/d['wide_fx_px'],(d['cy_px']-xy[1]-dy)/d['wide_fx_px']])
            hit=first_hit(p,direction,faces)
            assert hit is not None
            hits.append(hit)
    t,kind,name,axis,const,xyz=hits[12]
    result.update(material=kind,surface=name,static=kind!=3,depth_m=t,distance_m=float(np.linalg.norm(xyz-p)),
        xyz=xyz.tolist(),axis=axis,plane_m=const,same_face_25=sum(h[1:5]==hits[12][1:5] for h in hits))
    witness=read(case/'assigned-ray-witness.json')
    if a is not None:
        assert witness['measured_after_last_motor'] and witness['assigned']
        assert witness['frame_id']==i and np.array_equal(witness['xy'],xy)
        for key in ('ray','local'):
            w=witness.get(key)
            if w is None:continue
            world_error=None if not w['hit'] else float(np.linalg.norm(np.array(w['hit_xyz'])-xyz))
            result['physx_'+key]=dict(body=w['path'],distance_m=w['distance_m'],hit_xyz_error_m=world_error,
                                      agrees=bool(w['hit'] and world_error<.0001))
        ray=witness['ray']
        direction=(xyz-p)/np.linalg.norm(xyz-p)
        assert np.linalg.norm(np.array(ray['ray_origin'])-p)<1e-7
        assert np.linalg.norm(np.array(ray['direction'])-direction)<1e-7
    owner=read(H/'scores'/(case.name+'.json'))['anchor']
    result.update(owner_material=owner['material'],owner_xyz_difference_m=float(np.linalg.norm(np.asarray(owner.get('exact_xyz',owner['xyz']))-xyz)))
    assert kind==result['owner_material'] and result['owner_xyz_difference_m']<.0001
    return result

def main():
    cv2.setNumThreads(1)
    d=read(H/'design.json');scene=read(SCENE)['scene'];rows={}
    cases=sorted((H/'cases').glob('*/finished.txt'));assert len(cases)==14
    for finished in cases:
        r=verify_case(finished.parent,d,scene)
        rows[finished.parent.name]=r
    result=dict(cases=rows,assigned=sum(x['assigned'] for x in rows.values()),
        motor_ack=sum(x.get('motor_ack',False) for x in rows.values()),
        static=sum(x.get('static',False) for x in rows.values()),
        max_xyz_m=max(x['owner_xyz_difference_m'] for x in rows.values() if x['assigned']))
    out=Path(sys.argv[1]);out.write_text(json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
