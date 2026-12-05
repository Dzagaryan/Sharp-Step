import numpy as np,cv2,json,zlib,sys
from design_codec import HERE,data,ride_info,nearest,write
from profile_codec import project
from y_plane import YProjector
def check(row):
    d,_,cal,_,crop=ride_info('holdout');ids=np.array(row['ids'])
    result={}
    for k,(side,ii) in enumerate([('left',ids),('right',nearest(d['right_t'],d['left_t'][ids[[0,12,24]]]))]):
        roi=YProjector(cal,crop,k);path=data.CACHE/'long'/f'img_{side}.mp4'
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        assert cap.set(cv2.CAP_PROP_CONVERT_RGB,0) and cap.set(cv2.CAP_PROP_POS_FRAMES,int(ii[0]))
        vals={}
        for j in range(ii[0],ii[-1]+1):
            assert cap.grab()
            if j in ii:
                ok,img=cap.retrieve();assert ok
                a=project(img,cal,crop,k);b=roi(img);assert np.array_equal(a,b)
                vals[str(j)]=zlib.crc32(b)
        cap.release();result[side]=vals
    return result
if __name__=='__main__':
    cv2.setNumThreads(1);stage=sys.argv[1];lane=int(sys.argv[2]);lanes=int(sys.argv[3])
    for k,r in enumerate(json.loads((HERE/'design.json').read_text())[stage]):
        if k%lanes!=lane:continue
        dst=HERE/'roi'/stage/f"{r['b']}-{r['i']}.json"
        if not dst.exists():write(dst,check(r))
