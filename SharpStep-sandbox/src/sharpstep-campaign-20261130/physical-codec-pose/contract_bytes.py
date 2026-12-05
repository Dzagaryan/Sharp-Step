import sys,json,time,zlib,cv2,numpy as np
from design_codec import HERE,write
from wire_interface import prepare,HDR
def main(lane,lanes):
    cv2.setNumThreads(1)
    for k,row in enumerate(json.loads((HERE/'design.json').read_text())['new']):
        if k%lanes!=lane:continue
        dst=HERE/'png'/f"{row['b']}-{row['i']}.json"
        if dst.exists():continue
        obs,rig,ref,prep=prepare(row);res=[]
        for side,step,j,t,img in obs:
            start=time.thread_time_ns();ok,blob=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1]);enc=(time.thread_time_ns()-start)*1e-6
            assert ok;t0=time.thread_time_ns();out=cv2.imdecode(blob,cv2.IMREAD_GRAYSCALE);dec=(time.thread_time_ns()-t0)*1e-6
            assert np.array_equal(img,out)
            res.append(dict(side=side,step=step,id=j,raw=img.nbytes,bytes=blob.nbytes,pack_ms=enc,unpack_ms=dec))
        write(dst,res)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
