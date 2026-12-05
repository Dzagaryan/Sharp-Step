from acquire import *
from time import perf_counter_ns
def main():
    import os
    os.sched_setaffinity(0,{2,4,6});cv2.setNumThreads(3);out={}
    for ride in ('short','long'):
        ts=[];d,rig=io.info(ride)
        for win in io.read(P/'design.json')[ride][::4]:
            ids=np.concatenate(win['packets']);cap=cv2.VideoCapture(str(io.CACHE/ride/'img_left.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]-1)) and cap.read()[0]
            vals=[]
            for _ in ids:
                t=perf_counter_ns();ok,im=cap.read();assert ok
                a=cv2.resize(im,rig['shape'],interpolation=cv2.INTER_AREA)
                rgb=cv2.cvtColor(cv2.remap(a,*rig['maps'][0],cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
                vals.append((perf_counter_ns()-t)/1e6)
            cap.release();ts.extend(vals)
        out[ride]=dict(n=len(ts),median_p95_max_ms=np.quantile(ts,[.5,.95,1]).tolist(),mean_ms=float(np.mean(ts)))
    io.write(P/'hevc-host.json',out)
if __name__=='__main__':main()
