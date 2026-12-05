"""Frozen background false-ID stress test, no tag insertion, no quality selection."""
import os
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np,torch
from paths import H,B,read,write,digest
from processing import process_seq
from reader import Reader
from scipy.stats import beta
def block(lane):
 os.sched_setaffinity(0,{26+lane});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 root=B/'fast-confirm';design=read(root/'design.json')['clips'];fr=read(H/'frozen.json')
 arms=[fr['classical'],fr['network'],fr['chosen']['raw'],'raw/stock/0']
 for spec in design[lane::3]:
  k=spec['clip_id'];p=root/'images'/k/'38.npz';dst=H/'background'/f'{k}.json'
  if dst.exists():continue
  if not p.exists():write(dst,dict(available=False));continue
  with np.load(p) as z:
   imgs={l:z[f'raw_{l}_20'][:8] for l in (50,200)};ts=z['centers'][1:9]
  assert all(len(v)==8 for v in imgs.values());hits={}
  for l,raw in imgs.items():
   for arm in arms:
    m,c,multi=arm.split('/');reader=Reader(c,bool(int(multi)));seq=process_seq(m,raw,l,ts)
    hits[f'{arm}/{l}']=[[o['id'] for o in reader.step(v)] for v in seq]
  write(dst,dict(available=True,seed=spec['seed'],inputs_sha256=digest(p),hits=hits))
def main():
 with ProcessPoolExecutor(3) as ex:list(ex.map(block,range(3)))
 allrows=[read(p) for p in (H/'background').glob('*.json')];assert len(allrows)==60
 obs=[q for q in allrows if q['available']];methods={k.rsplit('/',1)[0] for k in obs[0]['hits']};tab={}
 for m in methods:
  rows=[sum([q['hits'][m+'/'+str(l)] for l in [50,200]],[]) for q in obs]
  w=sum(any(v) for v in rows);false=sum(bool(x) for seq in rows for x in seq);n=len(rows)
  tab[m]=dict(worlds=n,worlds_with_false=w,frames=sum(map(len,rows)),frames_with_false=false,world_upper95=float(beta.ppf(.95,w+1,n-w)) if w<n else 1.)
 write(H/'background-negatives.json',dict(assigned=len(allrows),available=len(obs),methods=tab))
if __name__=='__main__':main()
