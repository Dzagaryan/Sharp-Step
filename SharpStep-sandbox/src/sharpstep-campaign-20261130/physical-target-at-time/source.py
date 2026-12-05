"""Freeze camera-clock assignments, excluding earlier physical pose and recovery windows."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import cv2
import numpy as np

H=Path(__file__).resolve().parent
PROJ=H.parents[2]
C=PROJ/"runs/sharpstep-campaign-20261128"
sys.path.insert(0,str(C/"physical-pose"))
from data import calibration,load,CACHE
from octosense_replay import nearest
from octosense_read import read_protocol


def write(path,x):
    path.write_text(json.dumps(x,indent=1,allow_nan=False)+"\n")


def register():
    old=json.loads((C/"physical-pose-rescue/design.json").read_text())
    out={}
    for ride,offset,step in (("calibration",2.173,1.137),("holdout",36.173,5.173)):
        data,blocks,_=load(ride);tl=data["left_t"];tr=data["right_t"]
        excluded={s:set() for s in ("left","right")}
        for side in excluded:
            for f in (C/"physical-pose/frames").glob(f"{ride}-{side}-*.npz"):
                with np.load(f) as z:excluded[side].update(z["frame_id"].tolist())
        for w in old[ride]["windows"]:
            excluded["left"].update(w["left_ids"]);excluded["right"].add(w["right_id"])
        prev=[np.arange(b.rgb_idx[0][0,0]+j,b.rgb_idx[0][0,0]+j+12) for b in blocks for j in (100,400,700,1000)]
        prev += [np.arange(i-1,i+2) for i in np.flatnonzero(np.diff(tl)>=.015) if i>0]
        for ids in prev:
            excluded["left"].update(ids.tolist());excluded["right"].update(nearest(tr,tl[ids]).tolist())
        windows=[];bad_time=overlap=0
        for t in np.arange(offset,tl[-1]-tl[0]-.1,step):
            j=int(nearest(tl,t+tl[0]))
            a=j+np.array([-6,-3,0,3]);b=nearest(tr,tl[a])
            if (np.max(abs(tr[b]-tl[a]))>.002 or not np.all((np.diff(tl[a])>=.028)&(np.diff(tl[a])<=.032))):
                bad_time+=1;continue
            if excluded["left"].intersection(a) or excluded["right"].intersection(b):
                overlap+=1;continue
            excluded["left"].update(a.tolist());excluded["right"].update(b.tolist())
            windows.append(dict(j=j,left=a.tolist(),right=b.tolist(),t=tl[a].tolist(),rt=tr[b].tolist(),
                                block=min(7,int(8*(t-offset)/(tl[-1]-tl[0]-offset)))))
        out[ride]=dict(kept=len(windows),clock_rejected=bad_time,old_overlap=overlap,windows=windows)
    write(H/"design.json",out)


def read_ids(path,ids,shape):
    # The released videos have CFR PTS 0,100 Hz. Use a whole-second accurate
    # seek before the minimum requested frame to avoid scanning unwatched minutes.
    seek=max(0,int((ids[0]-2)//100))
    filter_="select='"+"+".join(f"eq(n,{int(i)-100*seek})" for i in ids)+f"',scale={shape[0]}:{shape[1]}"
    cmd=["ffmpeg","-nostdin","-v","error","-threads","2","-ss",str(seek),"-i",str(path),"-filter_threads","1",
         "-vf",filter_,"-frames:v",str(len(ids)),"-fps_mode","passthrough","-pix_fmt","gray","-f","rawvideo","pipe:1"]
    frames=np.frombuffer(subprocess.check_output(cmd),"u1").reshape(-1,shape[1],shape[0])
    assert len(frames)==len(ids)
    return frames


def capture(ride,side):
    cv2.setNumThreads(1)
    data,blocks,_=load(ride);rig=calibration(data,ride);s=int(side=="right")
    path=CACHE/("long" if ride=="holdout" else "short")/("img_"+side+".mp4")
    with path.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==read_protocol()[ride]["img_"+side+"_sha256"]
    fmt=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=nb_frames,start_pts,r_frame_rate","-of","json",str(path)]))["streams"][0]
    assert int(fmt["nb_frames"])==len(data[side+"_t"]) and int(fmt["start_pts"])==0 and fmt["r_frame_rate"]=="100/1"
    for block in (0,5):
        with np.load(C/"physical-pose/frames"/f"{ride}-{side}-{block}.npz") as z:
            i=int(z["frame_id"][0]); original=z["gray"][0]
        assert np.array_equal(read_ids(path,[i],rig["size"])[0],original),(ride,side,i)
    design=json.loads((H/"design.json").read_text())[ride]["windows"]
    dest=H/"frames"/ride
    dest.mkdir(exist_ok=True,parents=True)
    for m,w in enumerate(design):
        target=dest/f"{w['j']}-{side}.npz"
        img=read_ids(path,w[side],rig["size"])
        rect=np.stack([cv2.remap(f,*rig["maps"][s],cv2.INTER_LINEAR) for f in img])
        tmp=target.with_suffix(".part")
        with tmp.open("wb") as fh:np.savez_compressed(fh,ids=w[side],gray=rect)
        tmp.replace(target)
        if (m+1)%20==0:print(ride,side,m+1,len(design),flush=True)


if __name__=="__main__":
    register() if sys.argv[1]=="register" else capture(*sys.argv[1:])

