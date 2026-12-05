"""Decode actual clock-assigned frames, remap before crop, save primary image bytes."""
import os,sys,subprocess,hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import cv2
import numpy as np
from source import *
def inspect_sources():
    ledger={}
    for ride in RIDES:
        z=data(ride);cal=rig(z);doc={}
        for side in ('left','right'):
            f=CACHE/ride/f'img_{side}.mp4'
            with f.open('rb') as fp:digest=hashlib.file_digest(fp,'sha256').hexdigest()
            ff=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,width,height,r_frame_rate,start_pts,codec_name','-of','json',str(f)]))['streams'][0]
            assert int(ff['nb_frames'])==len(z[side+'_t']) and ff['r_frame_rate']=='100/1' and ff['start_pts']==0
            doc[side]=dict(sha256=digest,video=ff)
        with (CACHE/(RIDES[ride]+'-channels')/'channels.npz').open('rb') as fp:doc['channels_sha256']=hashlib.file_digest(fp,'sha256').hexdigest()
        doc.update(K=cal['K'][0].tolist(),P1=cal['P'][1].tolist(),baseline_m=cal['baseline'],nominal_depth_m_at_max_disp=float(-cal['P'][1][0,3]/160))
        ledger[ride]=doc
    with (CACHE/'short/data.h5').open('rb') as fp:ledger['short_HDF5_sha256']=hashlib.file_digest(fp,'sha256').hexdigest()
    write(HERE/'sources.json',ledger)
def read_block(file,ids,ch,cal):
    first,last=ids[0],ids[-1];targets=set(ids)
    cap=cv2.VideoCapture(str(file),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    out=[]
    for i in range(first,last+1):
        if i in targets:
            ok,frame=cap.read();assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==i+1
            small=cv2.resize(frame,(480,364),interpolation=cv2.INTER_AREA);im=cv2.remap(small,*cal['maps'][ch],cv2.INTER_LINEAR)
            out.append(cv2.cvtColor(im[74:290,48:432],cv2.COLOR_BGR2GRAY))
        else:assert cap.grab()
    cap.release();assert len(out)==len(ids)
    return np.stack(out)
def lane(arg):
    i,entries=arg;os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1)
    for ride,s in entries:
        dest=HERE/'images'/ride/(s['id']+'.npz');dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.is_file():continue
        cal=rig(data(ride))
        left,right=[read_block(CACHE/ride/f'img_{side}.mp4',s[side],j,cal) for j,side in enumerate(('left','right'))]
        tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,left=left,right=right,left_ids=s['left'],right_ids=s['right']);tmp.replace(dest)
        print(ride,s['id'],flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    inspect_sources();doc=read(HERE/'design.json')
    entries=[(ride,s) for ride in RIDES for s in doc[ride]['windows']]
    with ProcessPoolExecutor(3,mp_context=get_context("spawn")) as pool:list(pool.map(lane,[(i,entries[i::3]) for i in range(3)]))
