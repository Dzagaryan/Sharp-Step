from pathlib import Path
import json
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from data import HERE,load,ix,rotation
from evaluate import summary
sys.path.insert(0,str(HERE.parents[2]/'control_gs'))
import render

def image(cam,s,i):
    p=s['camera_position_m'][0,i].astype(float);rot=rotation(s,i).as_matrix()
    cam.paint(p,rot)
    gray=cv2.cvtColor(render.to_uint8(cam.linear),cv2.COLOR_RGB2GRAY)
    return gray,cam.depth.copy(),cam.ids.copy()
def projection(pose,ray,lens):
    q=Rotation.from_rotvec(pose[3:]).inv().apply(ray-pose[:3])
    return lens[2:]-lens[:2]*q[:,1:]/q[:,:1],q[:,0]
def sample(img,p):
    x=np.rint(p).astype(int);return img[np.clip(x[:,1],0,215),np.clip(x[:,0],0,383)]
def tracks(a,b,uv):
    args=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.005))
    p=uv.astype('f4')[:,None,:].copy()
    f,fs,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**args)
    r,rs,_=cv2.calcOpticalFlowPyrLK(b,a,f,None,**args)
    return f[:,0],fs.ravel().astype(bool)&rs.ravel().astype(bool)&(np.linalg.norm(r[:,0]-uv,axis=1)<=1.)
def scene(phase,spec,results):
    name=spec['family'];fc=spec['fork']
    m,s=load(phase,name+'-policy');_,other=load(phase,name+'-hold')
    i=ix(s['time_s'],fc);p=s['camera_position_m'][0,i].astype(float);r=rotation(s,i).as_matrix()
    cam=render.Renderer.from_pose(p,r,spec['seed']+3000000,True)
    cur,z,ids=image(cam,s,i);uv=cv2.goodFeaturesToTrack(cur,128,.015,7,blockSize=7)[:,0].astype(float)
    ref=sample(z,uv);ids0=sample(ids,uv)
    rays=np.column_stack([np.ones(len(uv)),(cam.lens[2:]-uv)/cam.lens[:2]])
    trace={'source':cur,'uv':uv,'source_depth':ref};rows=[]
    for h in (4,10):
        row=results[name,h*5];data=[]
        for branch,seq in [('policy',s),('hold',other)]:
            target,zd,visible_ids=image(cam,seq,i+h)
            pose=np.array(row[branch+'_pose'])
            gt,depth=projection(pose,rays*ref[:,None],cam.lens)
            visible=(depth>.02)&(gt[:,0]>=1)&(gt[:,0]<382)&(gt[:,1]>=1)&(gt[:,1]<214)
            visible=visible&(sample(visible_ids,gt)==ids0)&(abs(sample(zd,gt)-depth)<np.maximum(.025,.03*depth))
            obs,fb=tracks(cur,target,uv);ok=fb&(np.linalg.norm(obs-gt,axis=1)<=1.)
            data.append((gt,obs,visible,ok,fb))
            for field,val in dict(target=target,gt=gt,lk=obs,visible=visible,verified=ok,fb=fb).items():
                trace[str(h)+'_'+branch+'_'+field]=val
        good=data[0][2]&data[1][2]
        verified=good&data[0][3]&data[1][3]
        assert verified.sum()>0,name
        traces=dict(id=name,horizon_ms=h*5,total=len(uv),visible=int(good.sum()),verified=int(verified.sum()),
                    fb_armpoints=sum(int(d[4].sum()) for d in data),fb_bad_armpoints=sum(int((d[4]&~(d[2]&d[3])).sum()) for d in data))
        b=np.array(row['nominal_prediction']);d=np.array(row['increment'])
        for depth_name,depth in [('fixed',np.full(len(uv),3.)),('true',ref)]:
            xy=[projection(b+f*d,rays*depth[:,None],cam.lens)[0] for f in (0.,.5,1.)]
            for label,idx,mask in [('image',1,verified),('geometry',0,good)]:
                goal=[r[idx][mask] for r in data]
                def e(x,arm):return float(np.linalg.norm(x[mask]-goal[arm],axis=1).mean()/2)
                blind=(e(xy[1],0)+e(xy[1],1))/2;read=(e(xy[0],0)+e(xy[2],1))/2
                traces[depth_name+'_'+label]=dict(blind=blind,informed=read,gain=blind-read,wrong=(e(xy[2],0)+e(xy[0],1))/2)
        rows.append(traces)
    target=HERE/phase/'image-traces';target.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target/(name+'.npz'),**trace)
    return rows
def main(phase):
    cv2.setNumThreads(1)
    results={(r['id'],r['horizon_ms']):r for r in json.loads((HERE/phase/'families.json').read_text())}
    spec=json.loads((HERE/phase/'design.json').read_text())['clips'][::2]
    allrows=[r for s in spec for r in scene(phase,s,results)]
    sums={}
    for h in (20,50):
        g=[r for r in allrows if r['horizon_ms']==h]
        sums[str(h)]={key:summary([r[key] for r in g]) for key in ('fixed_image','true_image','fixed_geometry','true_geometry')}
        sums[str(h)]['counts']={k:sum(r[k] for r in g) for k in ('total','visible','verified','fb_armpoints','fb_bad_armpoints')}
    (HERE/phase/'image-check.json').write_text(json.dumps(dict(summary=sums,by_family=allrows),indent=2)+'\n')
    print({h:v['counts'] for h,v in sums.items()})
if __name__=='__main__':main(sys.argv[1])
