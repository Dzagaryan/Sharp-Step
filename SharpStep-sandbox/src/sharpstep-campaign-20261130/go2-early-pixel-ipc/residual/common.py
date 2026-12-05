from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from head import *
def assign_fast(img):
    uv,_=features(img)
    if not len(uv):return np.empty(0,int),np.empty((0,2),'f8')
    ev=cv2.cornerMinEigenVal(img,3);xx=np.round(uv).astype(int);scores=ev[xx[:,1].clip(0,img.shape[0]-1),xx[:,0].clip(0,img.shape[1]-1)]
    grid=np.floor(uv/60).astype(int);cell=(grid[:,1]*16+grid[:,0]).tolist();allowed=((grid[:,0]+grid[:,1])%2==0);eligible=np.flatnonzero(allowed)
    order=eligible[np.argsort(-scores[eligible],kind='stable')].tolist();xy=uv.tolist();ids=[];groups={}
    for i in order:
        num=cell[i];previous=groups.setdefault(num,[])
        if len(previous)>=6:continue
        x,y=xy[i]
        if any((x-a)*(x-a)+(y-b)*(y-b)<16 for a,b in previous):continue
        previous.append((x,y));ids.append(i)
    ix=np.asarray(ids,dtype=int);return ix,uv[ix].astype('f8')
def match_assigned():
    _,K=source_data();arch=archive();n=0;slots=0;cv2.setNumThreads(1)
    for split in ('train','val'):
        for w in windows(split):
            z=np.load(HERE/'records'/split/f"{w['j']}.npz");id,u=assign_fast(images(w,arch)[0][0]);np.testing.assert_array_equal(id,z['past_id']);np.testing.assert_array_equal(u,z['past_uv']);n+=len(id);slots+=1
    write(OUT/'equivalence.json',dict(windows=slots,compared_points=n,ids_and_coordinates='byte identical'))
if __name__=='__main__':match_assigned()
