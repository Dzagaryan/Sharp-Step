import argparse,hashlib,json,os,sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns,thread_time_ns
import cv2,numpy as np
R=Path(__file__).resolve().parent;S=R.parent;W=S.parent
sys.path[:0]=[str(W/'control_gs'),str(W/'restoration'),str(W)]
from headroom_gs import warp_operator,solve,remap,WEIGHTS
from restoration_gs import true_poses
from evaluate_feature_tracks import reference_tracks,follow_tracks
cv2.setNumThreads(1)
read=lambda p:json.loads(p.read_text())
D=read(R/'design.json');COR=S/'go2-gs-corpus-v1';PR=S/'north-star-motion-dev-v1/gs-predictions';OLD=S/'north-star-original-motion-range-v1/scores';HEAD=S/'go2-gs-headroom-v1'
RAD=read(HEAD/'radius.json')['radius_px'];META={c['clip_id']:c for c in read(COR/'manifest.json')['clips']}
def save(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.partial');temp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False,default=np.generic.item)+'\n');temp.replace(path)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rgbhash(im):return hashlib.sha256(np.ascontiguousarray(im)).hexdigest()
def ms(a,b):
 x=(a.astype('f4')-b)**2
 return [float(xx.mean(dtype='f8')) for xx in (x,x[8:-8,8:-8])]
def db(pair):return [float(10*np.log10(255**2/u)) if u else None for u in pair]
def timed(fn,*args):
 a=perf_counter_ns();u=thread_time_ns();v=fn(*args);cpu=(thread_time_ns()-u)*1e-6;wall=(perf_counter_ns()-a)*1e-6
 return v,(cpu,wall)
def working_map(pred):return warp_operator(pred,1.5,RAD)
def actual_map(pose,depth):return warp_operator(pose,depth,RAD)
def projected_raw(sharp,mapping):
 rgb=sharp.astype('f4')/255
 return sum(w*(rgb if src is None else remap(rgb,src)) for w,src,_ in mapping)*255
def images(raw,sharp,depth,true,est,i,clock):
 # S and C map builders only accept frozen predictions. RAW is the sole observed image passed to solve.
 outs={'raw':raw,'sharp':sharp};fw={}
 arms=('S','C','P','Z');shift=i%4
 for tag in arms[shift:]+arms[:shift]:
  if tag in ('S','C'):
   m,building=timed(working_map,est[tag][i])
  else:
   m,building=timed(actual_map,true,depth if tag=='Z' else 1.5)
  for n in ((2,4) if (i+arms.index(tag))%2==0 else (4,2)):
   ob,solving=timed(solve,raw,m,[n])
   outs[tag+str(n)]=ob[n]
   clock.append(dict(frame=i,arm=tag,steps=n,map_cpu_ms=building[0],map_wall_ms=building[1],solve_cpu_ms=solving[0],solve_wall_ms=solving[1]))
  fw[tag]=ms(projected_raw(sharp,m),raw)
 fw['identity']=ms(sharp,raw)
 return outs,fw
def track(img,truth,keep,ref=None):
 if not keep.any():return dict(epe=None,retention=None)
 held,err=ref if ref is not None else follow_tracks(img,truth,2.)
 e=np.clip(np.nan_to_num(err[-1,keep]/2.,nan=2.),0.,2.)
 return dict(epe=float(e.mean(dtype='f8')),retention=float(held[-1,keep].mean()))
def run(spec,dst):
 key=spec['clip'];starts=spec['starts'];old=read(OLD/('corpus-'+key+'.json'))['data']['20'];refw={w['first']:w for w in old['windows']}
 assert starts==[w['first'] for w in old['windows'] if w['ray']>=D['train_q75_px192']]
 res=dict(clip=key,split=spec['split'],seed=spec['seed'],windows=[],frames=[],archive_matches=[]);clock=[]
 if starts:
  meta=META[key];fp=COR/meta['frames'];mp=COR/meta['motion']
  assert sha(fp)==meta['artifact_sha256'][meta['frames']] and sha(mp)==meta['inputs_sha256'][mp.name]
  with np.load(fp) as z:raw=z['blur_20ms'];sharp=z['target'];depth=z['depth_z_m'];center=z['reference_s'];np.testing.assert_array_equal(z['frame_id'],np.arange(150))
  with np.load(PR/(key+'.npz')) as z:
   np.testing.assert_array_equal(center,z['ref_s']);np.testing.assert_array_equal(center+.010,z['ready_s'])
   good=z['history_valid'];est={k:z[k+'_joint'] for k in ('S','C')}
   assert all(not a[~good].any() for a in est.values())
  with np.load(mp) as z:true,pos,rot=true_poses(z)
  archive={w['start_frame']:w for w in read(HEAD/spec['split']/(key+'.json'))['windows']}
  for p in starts:
   gray=defaultdict(list);geom=refw[p];sub=slice(p,p+12);ww=[]
   for i in range(p,p+12):
    out,fw=images(raw[i],sharp[i],depth[i],true[i],est,i,clock)
    photos={k:dict(sha=rgbhash(v),photometry=db(ms(v,sharp[i]))) for k,v in out.items()}
    for k,v in out.items():gray[k].append(cv2.cvtColor(v,cv2.COLOR_RGB2GRAY))
    assert np.allclose(photos['raw']['photometry'],[old['psnr'][i],old['crop8'][i]],atol=1e-8,rtol=0)
    row=dict(frame=i,first=p,valid_history=bool(good[i]),photos=photos,forward_mse=fw);res['frames'].append(row);ww.append(row)
   truth,num,_=reference_tracks(gray['sharp'][0],depth[sub],pos[sub],rot[sub],max_depth=1.)
   sharp_lk=follow_tracks(gray['sharp'],truth,2.) if truth.shape[1] else None
   keep=sharp_lk[0][-1] if sharp_lk is not None else np.zeros(0,bool)
   assert (num,truth.shape[1],int(keep.sum()))==(geom['detected'],geom['geometric'],geom['support'])
   scores={k:track(img,truth,keep,sharp_lk if k=='sharp' else None) for k,img in gray.items()}
   for k in ('raw','sharp'):
    if keep.any():
     for field in ('epe','retention'):assert abs(scores[k][field]-geom['scores'][k][field])<1e-7
   if p in archive:
    a=archive[p]
    assert a['near_detected']==num and a['near_visible']==truth.shape[1]
    for k,legacy in [('raw','raw'),('S2','S_2'),('C2','C_2'),('P2','oracle_pose_2'),('Z2','oracle_depth_2'),('Z4','oracle_depth_4')]:
     y=a['scores'][legacy];assert y['near_sharp_eligible']==keep.sum()
     if keep.any():assert abs(y['near_epe_sum']/keep.sum()-scores[k]['epe'])<1e-6 and abs(y['near_tracked']/keep.sum()-scores[k]['retention'])<1e-8
     vals=[f['photos'][k]['photometry'][1] for f in ww]
     if all(v is not None for v in vals):assert abs(y['psnr_db']-np.mean(vals))<2e-5
    res['archive_matches'].append(p)
   res['windows'].append(dict(first=p,ray=geom['ray'],detected=num,geometric=int(truth.shape[1]),support=int(keep.sum()),scores=scores))
 save(dst/'scores'/(key+'.json'),res);save(dst/'timing'/(key+'.json'),clock)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--lane',type=int);a.add_argument('--clip');a.add_argument('--out',type=Path,default=R);args=a.parse_args()
 batch=[args.clip] if args.clip else D['lanes'][args.lane]
 for key in batch:run(next(c for c in D['jobs'] if c['clip']==key),args.out)
