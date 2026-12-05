import os,argparse,json,time,zlib,csv
from pathlib import Path
import numpy as np,cv2,torch
from camera import HERE,Camera,SETTINGS
from publish import Link
from oldval import windows,get_input,encode,db
def save(path,v):path.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def run(args):
    os.sched_setaffinity(0,set(range(24,24+args.cores)));cv2.setNumThreads(1)
    link=Link();torch.set_num_threads(args.torch)
    camera=Camera(max_past=args.past,workers=args.pool,registration=args.registration);rows=[]
    for ix,(key,start) in enumerate(list(windows())[:args.windows]):
        for n,(l,ms) in enumerate(SETTINGS):
            raw,ts,gt,sens=get_input(key,start,l,ms)
            fmt='csi2' if (ix+n)%2 else 'u16le'
            payload=[encode(q,fmt) for q in raw]
            refs={}
            if args.ref:
                with np.load(HERE/'references'/key/f'{start}-{l}.npz') as ar:refs={k:ar[k] for k in ('base','final')}
            camera.reset();idx=0;clock,arrival,omega=sens
            accepts=[];outputs=[];cost=[]
            real_start=time.perf_counter_ns()
            for j,(center,b) in enumerate(zip(ts,payload)):
                due=real_start+int(j*1e9/30) if args.pace else None
                if due is not None:
                    delay=(due-time.perf_counter_ns())*1e-9
                    if delay>0:time.sleep(delay)
                while idx<len(clock) and arrival[idx]<=center+ms/2000:
                    camera.push_imu(float(clock[idx]),float(arrival[idx]),omega[idx]);idx+=1
                def publication(frame,stage,image):
                    at,crc=link.send(frame,stage,image)
                    accepts.append((stage,at,crc))
                    outputs.append(image)
                tic=time.perf_counter_ns();cpu=time.process_time_ns()
                rec=camera.process(b,j,float(center),l,ms,publication,fmt=fmt)
                spent=(time.process_time_ns()-cpu)*1e-6
                row=dict(key=key,start=start,light=l,ms=ms,j=j,format=fmt,cpu_ms=spent,queue_ms=0 if due is None else (tic-due)*1e-6,**rec)
                for off,tag in [(0,'base'),(1,'final')]:
                    stage,at,crc=accepts[2*j+off];assert stage==('base' if off==0 else 'candidate')
                    row[tag+'_work_ms']=(at-tic)*1e-6;row[tag+'_ready_ms']=(at-(tic if due is None else due))*1e-6
                cost.append(row)
            for j in range(len(ts)):
                for off,tag in [(0,'base'),(1,'final')]:
                    out=outputs[2*j+off];assert zlib.crc32(out)==accepts[2*j+off][2]
                    cost[j][tag+'_db']=db(out[None],gt[j:j+1]);cost[j][tag+'_crc']=accepts[2*j+off][2]
                    if refs:
                        err=np.abs(out.astype('i2')-refs[tag][j]);cost[j][tag+'_max']=int(err.max());cost[j][tag+'_diff']=int((err!=0).sum());cost[j][tag+'_over1']=int((err>1).sum())
            rows+=cost
        print(key,start,len(rows),flush=True)
    camera.close();link.close()
    with (HERE/(args.tag+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--registration',choices=['dis','rotation'],default='dis');p.add_argument('--windows',type=int,default=30);p.add_argument('--cores',type=int,default=6)
    p.add_argument('--torch',type=int,default=2);p.add_argument('--pool',type=int,default=4);p.add_argument('--past',type=int,default=3)
    p.add_argument('--ref',action='store_true');p.add_argument('--pace',action='store_true');run(p.parse_args())
