from pathlib import Path
import os,json,sys,subprocess,h5py,numpy as np,cv2,hashlib
H=Path(__file__).resolve().parent;P=H.parents[2];C=P/'cache/octosense';OLD=H.parent/'physical-target-at-time'
sys.path.insert(0,str(OLD))
import source as legacy
from octosense_replay import nearest
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def rigdata():
    d,_,_=legacy.load('calibration');return d,legacy.calibration(d,'calibration')
def assign():
    d,_=rigdata();lt,rt=d['left_t'],d['right_t'];win=[];skip={};known=set()
    for m in read(OLD/'design.json')['calibration']['windows']:known.update(m['left'])
    for j in np.arange(17,len(lt)-5,13):
        li=j+np.array([-4,-2,0,2,5]);ri=nearest(rt,lt[li]);t=lt[j]-lt[0]
        sp=next(((s,a,b) for s,a,b in [('train',0,48),('val',48,64),('test',64,112)] if a+.15<=t<b-.15),None)
        reason=None
        if sp is None:reason='boundary'
        elif np.max(abs(lt[li]-rt[ri]))>.002:reason='stereo'
        elif np.max(abs(lt[li]-lt[j]-np.array([-.04,-.02,0,.02,.05])))>.001:reason='horizon'
        if reason:skip[reason]=skip.get(reason,0)+1;continue
        s,a,b=sp;win.append(dict(j=int(j),split=s,block=int((t-a)//4),left=li.tolist(),right=ri.tolist(),t=lt[li].tolist(),rt=rt[ri].tolist(),overlap_old=len(known.intersection(li)),clock=float(max(lt[j],rt[ri[2]]))))
    write(H/'design.json',dict(windows=win,skipped=skip,assigned=len(win)))
def capture(side):
    lane=int(side=='right');os.sched_setaffinity(0,{(16,18)[lane]});cv2.setNumThreads(1)
    d,rig=rigdata();windows=read(H/'design.json')['windows'];ids=np.unique(np.concatenate([w[side] for w in windows]));shape=rig['size'][::-1]
    path=C/'short'/f'img_{side}.mp4'
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==read(P/'octosense_replay_protocol.json')['calibration']['img_'+side+'_sha256']
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=nb_frames,start_pts,r_frame_rate','-of','json',str(path)]))['streams'][0]
    assert int(info['nb_frames'])==len(d[side+'_t']) and int(info['start_pts'])==0 and info['r_frame_rate']=='100/1'
    cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-i',str(path),'-filter_threads','1','-vf',f'scale={shape[1]}:{shape[0]}','-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','pipe:1']
    dest=H/'frames';dest.mkdir(exist_ok=True);a=np.lib.format.open_memmap(dest/(side+'.npy'),mode='w+',dtype='u1',shape=(len(ids),*shape));wanted=dict(zip(ids,range(len(ids))))
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        for i in range(len(d[side+'_t'])):
            v=proc.stdout.read(shape[0]*shape[1]);assert len(v)==np.prod(shape),(i,len(v))
            if i in wanted:a[wanted[i]]=cv2.remap(np.frombuffer(v,'u1').reshape(shape),*rig['maps'][lane],cv2.INTER_LINEAR)
        assert not proc.stdout.read(1);assert proc.wait()==0
    a.flush();np.save(dest/(side+'-ids.npy'),ids)
    print(side,len(ids),shape,flush=True)
if __name__=='__main__':assign() if sys.argv[1]=='design' else capture(sys.argv[1])
