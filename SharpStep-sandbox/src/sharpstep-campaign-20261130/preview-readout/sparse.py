"""A 24-times sparser full field. Search all dense coordinate phases using only the transmitted 64x54 future samples."""
import numpy as np
import cv2
cv2.setNumThreads(1)
def sparse_match(previous,point,future_sparse,late):
    assert future_sparse.shape==(54,64)
    px,py=point;target=np.asarray(late)
    bests=[]
    for ry in range(4):
        for rx in range(6):
            # Center candidate (6*q+rx,4*k+ry) and coordinates of its sparse samples in the old template.
            bx,by=5,5
            p=cv2.getRectSubPix(previous,(6*(2*bx)+1,4*(2*by)+1),(float(px-rx),float(py-ry)))[::4,::6]
            xc=max(0,int(np.ceil((target[0]-36-rx)/6))-bx);xe=min(64,int(np.floor((target[0]+36-rx)/6))+bx+1)
            yc=max(0,int(np.ceil((target[1]-24-ry)/4))-by);ye=min(54,int(np.floor((target[1]+24-ry)/4))+by+1)
            if ye-yc<11 or xe-xc<11:continue
            res=cv2.matchTemplate(future_sparse[yc:ye,xc:xe],p,cv2.TM_CCOEFF_NORMED)
            oy,ox=np.indices(res.shape);u=(ox+xc+bx)*6+rx;v=(oy+yc+by)*4+ry
            score=res-.00035*np.hypot(u-target[0],v-target[1])
            for i in np.argpartition(score.ravel(),-min(4,score.size))[-min(4,score.size):]:
                j,k=np.unravel_index(i,res.shape)
                bests.append((float(score[j,k]),float(res[j,k]),int(u[j,k]),int(v[j,k])))
    if not bests:return dict(uv=None,ncc=-1.,margin=0.,texture=0.)
    bests.sort(reverse=True);a=bests[0];b=next((v for v in bests if np.hypot(v[2]-a[2],v[3]-a[3])>4.),None)
    return dict(uv=[a[2],a[3]],ncc=a[1],margin=(a[0]-b[0] if b else 2.),texture=float(previous.std()))
def main(phase):
    from sample import H,read,save
    from matcher import grab
    rows=read(H/phase/'traces.json');out={}
    for r in rows:
        with np.load(H/phase/'frames'/(r['key']+'.npz')) as z:previous,future=z['frames'][-2:]
        points=np.array(r['latest_source']);ldata=np.ascontiguousarray(future[::4,::6]);assert ldata.nbytes==3456
        out[r['key']]=sparse_match(previous,points,ldata,np.array(r['late']))
    save(H/phase/'sparse.json',out)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
