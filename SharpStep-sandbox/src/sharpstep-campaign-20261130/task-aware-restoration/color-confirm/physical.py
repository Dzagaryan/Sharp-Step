"""Eight real JPEG streams, exact grayscale and an actual LK track on preassigned windows."""
import json,tarfile,sys
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;TASK=HERE.parent;ROOT=HERE.parents[3]
sys.path.insert(0,str(TASK))
from preserve_photon_luminance import restore_color
sys.path.insert(0,str(ROOT/'runs/sharpstep-campaign-20261128/student-restoration/portable'))
from photon_filter import filter_rgb
cv2.setNumThreads(1)
CFG=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
def trajectory(gray):
    first=cv2.goodFeaturesToTrack(gray[0],maxCorners=96,qualityLevel=.02,minDistance=6)
    if first is None:return np.empty((0,2),'f4'),np.empty(0,bool)
    xy=first;active=np.ones(len(first),bool)
    for a,b in zip(gray[:-1],gray[1:]):
        nxt,f,_=cv2.calcOpticalFlowPyrLK(a,b,xy,None,**CFG)
        back,v,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**CFG)
        active&=f[:,0].astype(bool)&v[:,0].astype(bool)&(np.linalg.norm(back[:,0]-xy[:,0],axis=1)<=2.)
        xy=nxt
    return xy,active
def run():
    cache=ROOT/'cache/grandtour-exposure';missions=[]
    for arc in sorted(cache.glob('*/hdr_frames.tar')):
        rows=[]
        with tarfile.open(arc) as f:
            names=sorted(x for x in f.getnames() if x.endswith('.jpeg'));assert len(names)==601
            for start in (60,180,300,420):
                source=[];filtered=[];grays=[];filtered_gray=[];delta=[];color=[]
                for nm in names[start:start+12]:
                    data=np.frombuffer(f.extractfile(nm).read(),'u1')
                    native=cv2.imdecode(data,cv2.IMREAD_UNCHANGED)
                    channels=1 if native.ndim==2 else native.shape[2]
                    if channels==1:x=cv2.cvtColor(native,cv2.COLOR_GRAY2RGB)
                    else:x=cv2.cvtColor(native,cv2.COLOR_BGR2RGB)
                    img=cv2.resize(x,(384,216),interpolation=cv2.INTER_AREA)
                    ph=filter_rgb(img,1000,20);res=restore_color(ph)
                    ga=cv2.cvtColor(ph,cv2.COLOR_RGB2GRAY);gb=cv2.cvtColor(res,cv2.COLOR_RGB2GRAY)
                    np.testing.assert_array_equal(ga,gb)
                    grays.append(ga);filtered_gray.append(gb)
                    delta.append(float(np.abs(res.astype('i2')-ph).mean()))
                    color.append(float(np.mean(np.max(img,axis=2)!=np.min(img,axis=2))))
                    source.append(ph);filtered.append(res)
                a,ok=trajectory(grays);b,ok2=trajectory(filtered_gray)
                np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(ok,ok2)
                rows.append(dict(start_offset=start,acquired_channels=channels,frames=12,full_rgb_mean_abs_change=float(np.mean(delta)),
                    fraction_pixels_with_nonzero_chroma=float(np.mean(color)),initial_points=len(a),cycle_valid=int(ok.sum()),
                    exact_all_LK=True))
        missions.append(dict(mission=arc.parent.name,windows=rows))
    assert len(missions)==8
    (HERE/'physical.json').write_text(json.dumps(dict(corpus='ANYmal GrandTour',target='unpaired delivered JPEG; no physical sharp truth',
        missions=missions,frames=384,exact_all_gray_and_LK=True),indent=1)+'\n')
    print([(v['mission'],v['windows'][0]['acquired_channels'],float(np.mean([r['fraction_pixels_with_nonzero_chroma'] for r in v['windows']]))) for v in missions])
if __name__=='__main__':run()
