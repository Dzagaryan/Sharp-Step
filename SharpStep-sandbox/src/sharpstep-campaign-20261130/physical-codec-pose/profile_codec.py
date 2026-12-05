import sys,json,cv2,time,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from codec import Demux,Decoder
from design_codec import HERE,BASE,data,ride_info,nearest,write,geo
from frontend import GrayPose
CVT=np.clip(np.rint((np.arange(256)-16)*255/219),0,255).astype('u1')
cpu=time.thread_time_ns
def project(image,cal,crop,ch):
    small=cv2.resize(image,cal['size'],interpolation=cv2.INTER_AREA);x,y=crop
    maps=[m[y:y+216,x:x+384] for m in cal['maps'][ch]]
    return cv2.remap(small,*maps,cv2.INTER_LINEAR)
def profile(row):
    cv2.setNumThreads(1);d,_,cal,rig,crop=ride_info('holdout');ids=np.array(row['ids']);anchors=nearest(d['right_t'],d['left_t'][ids[[0,12,24]]])
    sources={'cv-y':[],'cv-bgr':[],'ff-y':[],'ff-gray':[]};diag={};hashes={};diffs=[]
    for ch,(side,wants) in enumerate(zip(('left','right'),(ids,anchors))):
        path=data.CACHE/'long'/f'img_{side}.mp4';first=int(wants[0]);last=int(wants[-1]);access=(first//250)*250
        for method in sources:
            cost=defaultdict(int);frames=[];digest={};n=0;packets=0
            if method.startswith('cv'):
                cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
                if method=='cv-y':assert cap.set(cv2.CAP_PROP_CONVERT_RGB,0)
                assert cap.set(cv2.CAP_PROP_POS_FRAMES,access)
            else:
                demux=Demux(path,access);dec=Decoder(method=='ff-gray')
            for j in range(access,last+1):
                want=j in wants
                t=cpu()
                if method.startswith('cv'):
                    assert cap.grab();cost['demux_decode']+=cpu()-t
                    if want:
                        t=cpu();ok,img=cap.retrieve();assert ok
                        cost['retrieve_and_color']+=cpu()-t
                else:
                    packets+=demux.read(j);cost['demux']+=cpu()-t;t=cpu()
                    nal=demux.annex();cost['packet_copy_annex']+=cpu()-t;t=cpu()
                    img=dec.consume(demux.packet,want);cost['decode']+=cpu()-t
                n+=1
                if want:
                    t=cpu();sm=cv2.resize(img,cal['size'],interpolation=cv2.INTER_AREA);cost['resize']+=cpu()-t;t=cpu()
                    x,y=crop;maps=[m[y:y+216,x:x+384] for m in cal['maps'][ch]]
                    rect=cv2.remap(sm,*maps,cv2.INTER_LINEAR)
                    if method=='cv-bgr':rect=cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY)
                    cost['rect_final_copy']+=cpu()-t;frames.append(rect)
                    if method!='cv-bgr':digest[str(j)]=hashlib.blake2b(img,digest_size=16).hexdigest() if img.flags.c_contiguous else hashlib.blake2b(img.tobytes(),digest_size=16).hexdigest()
            if method.startswith('cv'):cap.release()
            else:dec.close();demux.close()
            sources[method].append(frames);hashes[(ch,method)]=digest
            diag[f'{side}-{method}']=dict(frames=n,selected=len(wants),bytes=packets,cpu_ms={k:v*1e-6 for k,v in cost.items()})
        assert hashes[ch,'ff-y']==hashes[ch,'cv-y']
        same=hashes[ch,'ff-y']==hashes[ch,'ff-gray']
        diffs.append(same)
    ref=geo.integral(d,d['left_t'][ids[0]],d['left_t'][ids[-1]],cal['axes'][0]);angles={}
    for m in ('cv-bgr','ff-y','expanded'):
        L,R=sources['ff-y' if m=='expanded' else m]
        if m=='expanded':L=[cv2.LUT(x,CVT) for x in L];R=[cv2.LUT(x,CVT) for x in R]
        state=GrayPose('light',rig)
        for i,a in enumerate(L):value=state.push(a,R[i//12] if i in (0,12,24) else None)
        q,label=value;truth=np.rad2deg(ref.magnitude())
        err=truth if q is None else np.rad2deg((ref.inv()*q).magnitude())
        angles[m]=dict(path=label,err=err,useful=bool(q is not None and err<=2 and err<truth and (truth<1 or err<np.rad2deg((q*ref).magnitude()))))
    return dict(b=row['b'],i=row['i'],j=row['j'],ff_against_cv_bitwise=True,gray_flag_equal=diffs,diag=diag,angles=angles)
if __name__=='__main__':
    rows=json.loads((HERE/'design.json').read_text())['dev']
    for k,row in enumerate(rows):
        if k%3!=int(sys.argv[1]):continue
        out=profile(row);write(HERE/'profiles'/f'{k}.json',out);print(k,flush=True)
