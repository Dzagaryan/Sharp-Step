import os,cv2,numpy as np
from render_tags import *
from reader import Reader,decode,unwrap
from imaging import kernel
def main():
 cv2.setNumThreads(1);os.sched_setaffinity(0,{29});s=specs('dev')[0];cam=scene(s,'dev');t=cam.centers[38];u,v=boards(cam,s,'dev',38)[:2]
 ref=np.zeros((216,384,3));ts=render.quadrature(np.array([t]),20,48)[0][0];p,r=cam.poses(ts);k=cam.lens.copy()
 for x in (-.25,.25):
  for y in (-.25,.25):cam.lens[:]=k+[0,0,x,y];ref+=.25*kernel(cam,p,r)
 cam.lens[:]=k;empty=rad(cam,t,20,u[:0],v[:0]);err=np.max(abs(empty-ref));assert err<2e-13,err
 # Every input sample superposes the new opaque material before quantization.
 sample=rad(cam,t,20,u,v);expected=read(H/'captures/dev'/s['clip_id']/'complete.json');assert expected['available'];visible=np.abs(sample-empty).mean(2)>1e-8
 for pgt in read(H/'captures/dev'/s['clip_id']/'truth.json')[0]:
  if pgt['eligible']:
   # A subpixel center of each fixed square must lie in the modified part of the frame.
   xc,yc=np.round(np.mean(pgt['corner'],axis=0)).astype(int);assert visible[yc-1:yc+2,xc-1:xc+2].any()
 counts={}
 for ident in (105,111,118):
  for n in range(5):
   code=cv2.aruco.generateImageMarker(D,ident,8);ee=np.array([0,5,14,30]);nn=ee[:n];code[1+nn//6,1+nn%6]=255-code[1+nn//6,1+nn%6];im=np.full((216,384),'255','u1');im[56:120,155:219]=cv2.resize(code,(64,64),interpolation=cv2.INTER_NEAREST)
   counts[f'{ident}/{n}']={k:[a['id'] for a in Reader(k,False).step(im)] for k in ('stock','strict','tight')}
   if n==0:assert all(w==[ident] for w in counts[f'{ident}/{n}'].values())
   if n in (1,2):assert counts[f'{ident}/{n}']['strict']==[] and counts[f'{ident}/{n}']['tight']==[ident]
   if n>=3:assert counts[f'{ident}/{n}']['tight']==[]
 write(H/'optics-check.json',dict(native_original_no_boards_max_linear=err,printed_pixels=int(visible.sum()),all_pixels=visible.size,checked_exposure_poses=len(ts),spatial_rays=4,opencv_correction_table=counts))
if __name__=='__main__':main()
