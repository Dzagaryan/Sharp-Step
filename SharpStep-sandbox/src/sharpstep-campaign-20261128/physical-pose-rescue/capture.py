"""Decode only assigned source pixels, with a byte-identical prior anchor in every seek."""
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from register import HERE
from data import CACHE,CAMPAIGN,load,calibration
from octosense_read import read_protocol


def main(ride,side):
    data,_,_=load(ride);shape=calibration(data,ride)["size"]
    folder=CACHE/("short" if ride=="calibration" else "long")
    src=folder/f"img_{side}.mp4"
    with src.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==read_protocol()[ride][f"img_{side}_sha256"]
    d=json.loads((HERE/"design.json").read_text())[ride]["windows"]
    sentinels={}
    for b in range(6):
        with np.load(CAMPAIGN/"physical-restoration/observations"/f"{ride}-{side}-{b}.npz") as z:
            for i,img in zip(z["ids"],z["gray"]):
                sentinels[int(i)]=hashlib.sha256(img.tobytes()).hexdigest()
    trace=[]
    for group in range(8):
        rows=[v for v in d if v["bin"]==group]
        wanted=[v["left_ids"] if side=="left" else [v["right_id"]] for v in rows]
        marker=min(sentinels,key=lambda x:abs(int(x)-wanted[0][0]))
        first=min(marker,wanted[0][0]);seek=max(0,first//100-1)
        # The source has a CFR 100 fps presentation grid with start_pts=0.
        shift=100*seek
        expressions=[f"eq(n,{marker-shift})"]
        for ids in wanted:
            a,b=int(ids[0])-shift,int(ids[-1])-shift
            if side=="right":
                expressions.append(f"eq(n,{a})")
            else:
                assert np.array_equal(np.array(ids)-ids[0],10*np.arange(12)//3)
                phases="+".join(f"eq(mod(n-{a},10),{k})" for k in (0,3,6))
                expressions.append(f"between(n,{a},{b})*({phases})")
        points=sorted({marker}|{i for indices in wanted for i in indices})
        filt="select='"+"+".join(expressions)+f"',scale={shape[0]}:{shape[1]}"
        cmd=["ffmpeg","-hide_banner","-nostdin","-loglevel","error","-threads","2","-ss",str(seek),
             "-t",str((points[-1]-shift+2)/100),"-i",str(src),"-filter_threads","1","-vf",filt,
             "-fps_mode","passthrough","-pix_fmt","gray","-f","rawvideo","pipe:1"]
        raw=subprocess.check_output(cmd)
        ims=np.frombuffer(raw,"u1").reshape(-1,shape[1],shape[0])
        assert len(ims)==len(points),(group,side,len(ims),len(points))
        frames=dict(zip(points,ims))
        assert hashlib.sha256(frames[marker].tobytes()).hexdigest()==sentinels[marker],(ride,group,side,marker)
        for w,indices in zip(rows,wanted):
            dest=HERE/"frames"/f"{ride}-{w['id']:03d}-{side}.npz"
            tmp=dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,frame_id=indices,gray=np.stack([frames[i] for i in indices]))
            tmp.replace(dest)
        trace.append(dict(bin=group,seek_s=seek,verified_frame=marker,verified_sha256=sentinels[marker],count=len(rows)))
        print(ride,side,group,len(rows),flush=True)
    (HERE/"logs"/f"{ride}-{side}-seek.json").write_text(json.dumps(trace,indent=2)+"\n")


if __name__=="__main__":
    main(*sys.argv[1:])
