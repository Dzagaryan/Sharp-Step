import os,sys,ctypes
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2
from scipy.spatial.transform import Rotation as R
from paths import H,P,B,RUN,DEV,NEW,read,write,module
sys.path.insert(0,str(RUN/'north-star-fast-turn-preview-optics-dev-v1'))
from imaging import render,TileNoise,fast_sharp
D=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
LIB=ctypes.CDLL(str(H/'native_marker.so'));LIB.set_boards.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p];LIB.add_group.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9
LIB.set_boards.restype=None;LIB.add_group.restype=None
MEM=np.stack([cv2.aruco.generateImageMarker(D,i,8)[1:7,1:7]>127 for i in range(len(D.bytesList))])
BOOK=np.concatenate([np.rot90(MEM,k,axes=(1,2)) for k in range(4)])
K=np.array([276,276,191.5,107.5])
def source(phase):return DEV if phase=='dev' else NEW
def scene(spec,phase):
 root=source(phase);key=spec['clip_id'];cam=render.Renderer(root/'motion'/(key+'.npz'),spec['scene_seed'],True);cam.call=fast_sharp()
 a=read(root/'geometry'/(key+'.json'))['scene'] if (root/'geometry'/(key+'.json')).exists() else cam.scene
 cam.bounds[:]=a['bounds_min_m']+a['bounds_max_m'];cam.boxes[:]=[v['min_m']+v['max_m'] for v in a['objects']];return cam
def location(cam,p,r):
 return (p-cam.origin)@cam.basis,cam.basis.T@r
def project(point,p,rot):
 d=(point-p)@rot
 return K[2:]-K[:2]*d[:,1:]/d[:,:1],d[:,0]
def pattern(rng,ID,nearmiss):
 p=np.ones((10,10),'u1')
 if ID>=0:p[1:9,1:9]=cv2.aruco.generateImageMarker(D,ID,8)//255
 else:
  core=np.zeros((8,8),'u1');b=MEM[rng.integers(len(MEM))].copy().ravel();dist=3 if nearmiss else 7
  while True:
   q=b.copy();ii=rng.choice(36,size=dist,replace=False);q[ii]=~q[ii];q=q.reshape(6,6)
   if (BOOK!=q).sum((1,2)).min()>=min(5,dist):break
  core[1:7,1:7]=q.astype('u1');p[1:9,1:9]=core
 return p
def boards(cam,spec,phase,st):
 ordinal=spec.get('tag_ordinal',int(spec['clip_id'])-1);rng=np.random.default_rng(spec['scene_seed']+4502121)
 ids=rng.choice(np.arange(0,100) if phase=='dev' else np.arange(120,587),size=4,replace=False)
 sizes=np.array([14.,20.,28.,40.]);rng.shuffle(sizes);params=[];arts=[];markers=[]
 pos,rot=cam.poses(cam.centers[st:st+1]);p,r=location(cam,pos[0],rot[0]);negative=ordinal%5==4
 for j,u in enumerate([58,142,234,319]):
  v=rng.uniform(65,150);u+=rng.uniform(-7,7);z=rng.uniform(.78,1.35);center=p+r@np.array([z,(K[2]-u)*z/K[0],(K[3]-v)*z/K[1]])
  a=r@R.from_euler('zyx',[rng.uniform(-28,28),rng.uniform(-18,18),rng.uniform(-18,18)],degrees=True).as_matrix()
  dx,dy,normal=-a[:,1],-a[:,2],a[:,0];s=sizes[j]*(1 if phase=='dev' else rng.uniform(.93,1.07))*z/K[0]
  is_absent=(negative and ordinal%10==9) or (not negative and j==3 and ordinal%3==2)
  ID=-1 if negative or j==3 else int(ids[j]);contrast=([.23,.47,.77] if phase=='dev' else [.28,.43,.70])[(j+ordinal)%3]
  mean=rng.uniform(.17,.28);lo,hi=mean*(1-contrast),mean*(1+contrast)
  geom=np.array([center+x*dx*s/2+y*dy*s/2 for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]])
  if not is_absent:
   params.append(np.r_[center,dx,dy,normal,s,lo,hi]);arts.append(pattern(rng,ID,j%2==1))
  markers.append(dict(id=ID,absent=is_absent,corner=geom,side=float(sizes[j]),contrast=contrast,slot=j))
 return np.ascontiguousarray(params,'f8').reshape(-1,15),np.ascontiguousarray(arts,'u1').reshape(-1,10,10),markers
def rad(cam,t,ms,boards,art):
 LIB.set_boards(len(boards),boards.ctypes.data,art.ctypes.data)
 times=render.quadrature(np.array([t]),ms,48)[0][0] if ms else np.array([t]);p,r=cam.poses(times)
 p=np.ascontiguousarray((p-cam.origin)@cam.basis);r=np.ascontiguousarray(cam.basis.T@r);out=np.zeros((216,384,3),'f8');mat=np.zeros(len(p),'u1')
 for dx in (-.25,.25):
  for dy in (-.25,.25):
   k=cam.lens.copy();k[2:]+=[dx,dy];args=[k,p,r,cam.bounds,cam.boxes,cam.atlas,cam.atlas,mat,out]
   LIB.add_group(0,216,216,384,len(p),cam.atlas.shape[1],*[a.ctypes.data for a in args])
 return (out*(.25 if ms else 12.)).clip(0,1)
def truth(cam,t,markers):
 wpos,wrot=cam.poses(np.array([t]));cam.paint(wpos[0],wrot[0]);p,r=location(cam,wpos[0],wrot[0]);out=[]
 for m in markers:
  quad=m['corner'];uv,z=project(quad,p,r);xy=np.stack(np.meshgrid(np.linspace(.03,.97,9),np.linspace(.03,.97,9)),-1).reshape(-1,2);sample=quad[0]+xy[:,:1]*(quad[1]-quad[0])+xy[:,1:]*(quad[3]-quad[0]);pix,depth=project(sample,p,r);ij=pix.round().astype(int);inside=(ij>=0).all(1)&(ij<[384,216]).all(1)&(depth>0)
  visible=np.zeros(len(depth),bool);q=ij[inside];visible[inside]=depth[inside]<=cam.depth[q[:,1],q[:,0]]+.002
  v=dict(m);v['corner']=uv.tolist();v.update(center_depth_m=float(z.mean()),visibility=float(visible.mean()),side_px=float(np.linalg.norm(uv-np.roll(uv,1,axis=0),axis=1).mean()),eligible=bool(not m['absent'] and m['id']>=0 and np.all(uv>=2) and np.all(uv<[382,214]) and visible.mean()>=.9));out.append(v)
 return out
def render_one(phase,spec):
 key=spec['clip_id'];out=H/'captures'/phase/key;out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return
 root=source(phase);status=read(root/'outcomes'/(key+'.json'));st=38
 if not set(range(st,st+8))<=set(status['eligible_frames']):write(out/'complete.json',dict(native=status['status'],available=False));return
 cam=scene(spec,phase);pa,art,markers=boards(cam,spec,phase,st);truths=[];images={'sharp':[],'raw50':[],'raw200':[]};times=cam.centers[np.arange(st,st+8)]
 for i,t in enumerate(times):
  truths.append(truth(cam,t,markers));s=rad(cam,t,0,pa,art);images['sharp'].append(render.to_uint8(s));photo=rad(cam,t,20,pa,art)
  for l in (50,200):
   sampler=TileNoise(spec['seed']+955813,l,'serial',pin=False);sampler.prepare(i+st,20);raw=sampler.acquire(photo,i+st,20);sampler.close();images['raw'+str(l)].append(raw)
 np.savez_compressed(out/'observations.npz',centers=times,**{k:np.stack(v) for k,v in images.items()});write(out/'truth.json',truths)
 write(out/'complete.json',dict(native=status['status'],available=True,clip=key,seed=spec['seed'],scene_seed=spec['scene_seed'],frames=list(range(st,st+8)),negative=not any(m['id']>=0 and not m['absent'] for m in markers),art_sha=__import__('hashlib').sha256(art.tobytes()).hexdigest()))
def specs(phase):
 if phase=='dev':
  rows=read(DEV/'design.json')['clips'];return [dict(rows[k],tag_ordinal=i) for i,k in enumerate([0,5,11,17,23,29])]
 return read(NEW/'design.json')['clips']
def lane(arg):
 i,phase=arg;os.sched_setaffinity(0,{(26,27,28)[i]});cv2.setNumThreads(1)
 for s in specs(phase)[i::3]:render_one(phase,s);print(phase,s['clip_id'],flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,sys.argv[1]) for i in range(3)]))
