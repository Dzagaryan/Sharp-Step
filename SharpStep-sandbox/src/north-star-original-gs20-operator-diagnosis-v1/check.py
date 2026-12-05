"""Отдельная проверка рабочих S/C, которой доступны только исходный RAW и разрешённые прогнозы."""
import json,sys,hashlib
from pathlib import Path
import cv2,numpy as np
R=Path(__file__).resolve().parent;W=R.parents[1];S=R.parent
sys.path[:0]=[str(W/'control_gs'),str(W/'restoration'),str(W)]
from headroom_gs import warp_operator,solve
cv2.setNumThreads(1)
def check():
 D=json.loads((R/'design.json').read_text());proof={}
 for split in ('validation','test'):
  spec=next(c for c in D['jobs'] if c['split']==split and c['starts'])
  k=spec['clip'];row=json.loads((R/'scores'/(k+'.json')).read_text());fr={r['frame']:r for r in row['frames']}
  with np.load(S/'go2-gs-corpus-v1/frames'/(k+'.npz')) as fs:raw=fs['blur_20ms']
  with np.load(S/'north-star-motion-dev-v1/gs-predictions'/(k+'.npz')) as pp:
   fields={a:pp[a+'_joint'] for a in ('S','C')}
  for i in range(spec['starts'][0],spec['starts'][0]+12):
   for a in fields:
    for n,y in solve(raw[i],warp_operator(fields[a][i],1.5,0.),[2,4]).items():
     if n:assert hashlib.sha256(np.ascontiguousarray(y)).hexdigest()==fr[i]['photos'][a+str(n)]['sha']
  proof[split]=dict(clip=k,first=spec['starts'][0],frames=12,matched_restored_rgb=48,opened_image_fields=['blur_20ms'],opened_pose_fields=['S_joint','C_joint'])
 (R/'working-isolation.json').write_text(json.dumps(proof,indent=2)+'\n')
if __name__=='__main__':check()
