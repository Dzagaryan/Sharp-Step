from summary import *
from scipy.spatial import cKDTree
def geom(a,b,K,D):
 if len(a)<8:return np.zeros(len(a),bool)
 u,v=[cv2.fisheye.undistortPoints(p[:,None].astype('f8'),K,D).reshape(-1,2)*K[0,0] for p in (a,b)]
 cv2.setRNGSeed(13011);h,hm=cv2.findHomography(u,v,cv2.RANSAC,1.4,maxIters=600,confidence=.995)
 cv2.setRNGSeed(13011);f,fm=cv2.findFundamentalMat(u,v,cv2.FM_RANSAC,1.,.995,500)
 yes=np.zeros(len(a),bool)
 for m,s in ((h,hm),(f,fm)):
  if m is not None and m.shape==(3,3) and np.isfinite(m).all() and s is not None and s.sum()>=8:yes|=s.ravel().astype(bool)
 return yes
def main():
 cv2.setNumThreads(1);z=dict(np.load(H/'point-forecasts.npz'));z.update(dict(np.load(H/'full-control.npz')));images=np.load(PREV/'working-rgb'/f'{MISSION}.npy',mmap_mode='r')
 d=np.load(H/'signals.npz');K,D=d['K'],d['D'];det=cv2.SIFT_create(nfeatures=750,contrastThreshold=.015);mat=cv2.BFMatcher();rows=[]
 for j in range(0,599,10):
  a,b=images[j+1],images[j+2];u,da=det.detectAndCompute(a,None);v,db=det.detectAndCompute(b,None)
  if min(len(u),len(v))<2:continue
  fw=mat.knnMatch(da,db,k=2);rv=mat.knnMatch(db,da,k=2)
  back={(x.trainIdx,x.queryIdx) for x,y in rv if x.distance<.78*y.distance};pairs=[(x.queryIdx,x.trainIdx) for x,y in fw if x.distance<.78*y.distance and (x.queryIdx,x.trainIdx) in back]
  if len(pairs)<8:continue
  qa,qb=np.array([(u[x].pt,v[y].pt) for x,y in pairs],dtype='f4').transpose(1,0,2);flag=geom(qa,qb,K,D)
  has=z['has'][j];dist,ix=cKDTree(z['initial'][j,has]).query(qa);ok=flag&(dist<=3);qa,qb,ix=qa[ok],qb[ok],ix[ok]
  if not len(qa):continue
  xy=z['initial'][j,has][ix];central=abs((4*qa[:,1]+1.5-640)*.000025)<=.005;measures={}
  for m in ('routed','ordinary','full_sensor','full_routed','old_gyro_flow'):
   x=qa+z['pred_'+m][j,has][ix]-xy;e=.4*np.linalg.norm(x-qb,axis=1)
   estimates,st,er=cv2.calcOpticalFlowPyrLK(a,b,qa[:,None],x[:,None].astype('f4').copy(),winSize=(15,15),maxLevel=2,criteria=(3,14,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
   le=.4*np.where(st[:,0]>0,np.linalg.norm(estimates[:,0]-qb,axis=1),20)
   measures[m]=[float(e.mean()),float(e[central].mean()) if central.any() else None,float(le.mean())]
  rows.append(dict(j=j,n=len(qa),ncentral=int(central.sum()),metrics=measures))
 out={}
 for idx,tag in enumerate(('all','central','late_lk')):
  vals=[r for r in rows if r['metrics']['ordinary'][idx] is not None];b=np.array([r['j']//50 for r in vals]);s={k:np.array([r['metrics'][k][idx] for r in vals]) for k in rows[0]['metrics']}
  out[tag]=dict(n=sum(r['n' if idx!=1 else 'ncentral'] for r in vals),windows=len(vals),means={k:float(v.mean()) for k,v in s.items()},gain=interval(s['ordinary']-s['routed'],b),full_gain=interval(s['full_sensor']-s['full_routed'],b))
 write(H/'sift-results.json',dict(groups=out,windows=rows))
if __name__=='__main__':main()
