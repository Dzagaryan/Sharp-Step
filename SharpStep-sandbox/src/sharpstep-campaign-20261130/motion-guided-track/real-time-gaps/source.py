"""Audit camera source clocks and extract every assigned contiguous native stereo frame."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import sys
import tarfile
import cv2
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[3]
PRIOR=ROOT/'runs/sharpstep-campaign-20261128/physical-pose'
sys.path.insert(0,str(PRIOR))
from data import load,calibration,CACHE
from octosense_replay import nearest,stream_frames
def write(name,data):
    (H/name).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
def read(name):return json.loads((H/name).read_text())
def scan(t,nominal,seq=None):
    d=np.diff(t); a=np.flatnonzero(d>=nominal*1.5);b=np.flatnonzero((d>=nominal*1.5)&(d>=.15))
    return dict(pairs=len(d),nonincreasing=int(sum(d<=0)),max_ms=float(1000*np.max(d)),
        short_or_long=len(a),large=len(b),bad_sequence=None if seq is None else int(sum(np.diff(seq)!=1)),
        events=[[int(i),round(d[i]*1000,5)] for i in a])
def audit():
    sys.path[:0]=[str(ROOT),str(ROOT/'cache/grandtour-cadence/python')]
    from grandtour_read import zarr_array
    gt={}
    for p in sorted((ROOT/'cache/grandtour-exposure').glob('*/*hdr_front.tar')):
        with tarfile.open(p) as t:
            times=zarr_array(t,'hdr_front/timestamp'); ids=zarr_array(t,'hdr_front/sequence_id')
        gp=p.with_name('hdr_frames.tar')
        has=gp.exists()
        gt[p.parent.name]=dict(all=scan(times,.1,ids),paired=None)
        if has:
            with tarfile.open(gp) as t: pix=sorted(int(n.split('/')[-1][:-5]) for n in t.getnames() if n.endswith('.jpeg'))
            assert pix==list(range(100,701))
            gt[p.parent.name]['paired']=scan(times[pix],.1,ids[pix])
    octo={}
    for ride in ('calibration','holdout'):
        d,_,_=load(ride);octo[ride]={s:scan(d[s+'_t'],.01) for s in ('left','right')}
    ros={}
    for p in sorted((ROOT/'cache/jeplo').glob('*/rosbag.db3')):
        with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as db:
            ros[p.parent.name]=[n for n,t in db.execute('select name,type from topics') if 'image' in t.lower() or 'camera' in n.lower()]
    write('inventory.json',dict(grandtour=gt,octo=octo,ros_camera_topics=ros))
def capture(ride):
    data,blocks,_=load(ride);rig=calibration(data,ride)
    clock=data['left_t'];times=data['right_t']
    wins={f'b{b}-n{j}':np.arange(block.rgb_idx[0][0,0]+j,block.rgb_idx[0][0,0]+j+12)
          for b,block in enumerate(blocks) for j in [100,400,700,1000]}
    for i in np.flatnonzero(np.diff(clock)>=.015):
        if i>0:wins[f'gap-{i}']=np.arange(i-1,i+2)
    bank={}
    for side in ('left','right'):
        ix={w:(a if side=='left' else nearest(times,clock[a])) for w,a in wins.items()}
        ids=np.unique(np.concatenate(list(ix.values())))
        spans=np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1);p=CACHE/('short' if ride=='calibration' else 'long')/('img_'+side+'.mp4')
        with closing(stream_frames(p,rig['size'],spans)) as frames:
            images={j:cv2.remap(next(frames),*rig['maps'][int(side=='right')],cv2.INTER_LINEAR) for j in ids}
            assert next(frames,None) is None
        for w,a in ix.items():
            bank[w+'_'+side]=np.stack([images[i] for i in a]);bank[w+'_'+side+'_id']=a
            bank[w+'_'+side+'_t']=(clock if side=='left' else times)[a]
    np.savez(H/(ride+'.npz'),**bank)
if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1]=='audit':audit()
    else:capture(sys.argv[1])
