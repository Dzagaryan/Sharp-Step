from pathlib import Path
import subprocess
import numpy as np

def apply(frames,light,ms,multiplier):
    photons=light*ms/8
    # The GAT is in electron units. The 8-bit stream is planar GBR throughout.
    scale=255/(2*np.sqrt(photons+.375+9))
    cube=2*np.sqrt(np.asarray(frames,dtype=np.float32)*(photons/255)+.375+9)
    gbr=np.rint(cube*scale).clip(0,255).astype("u1")[:,:,:,[1,2,0]].transpose(0,3,1,2)
    strength=scale*multiplier
    base=f"bm3d=sigma={strength:.6f}:block=8:bstep=4:group=8:range=9:mstep=2"
    chain=f"[0:v]split[a][b];[a]{base}:estim=basic[c];[b][c]{base}:estim=final:ref=1[out]"
    h,w=frames.shape[1:3]
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-threads","1","-filter_complex_threads","1",
         "-f","rawvideo","-pix_fmt","gbrp","-s",f"{w}x{h}","-i","pipe:0",
         "-filter_complex",chain,"-map","[out]","-threads","1","-f","rawvideo","-pix_fmt","gbrp","pipe:1"]
    proc=subprocess.run(cmd,input=gbr.tobytes(),capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    arr=np.frombuffer(proc.stdout,"u1").reshape(len(frames),3,h,w)[:,[2,0,1]].transpose(0,2,3,1)
    z=np.maximum(arr.astype("f4")/scale,1)
    inv=.25*z**2+np.sqrt(1.5)/4/z-11/8/z**2+5*np.sqrt(1.5)/8/z**3-1/8-9
    return np.ascontiguousarray(np.rint(inv*255/photons).clip(0,255).astype("u1"))
