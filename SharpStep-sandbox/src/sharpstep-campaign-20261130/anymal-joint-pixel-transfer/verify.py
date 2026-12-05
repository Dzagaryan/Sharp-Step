from experiment import *
from scipy.spatial import cKDTree
def main():
 d=dict(np.load(H/'signals.npz'));spec=read(H/'FROZEN.json');m=pickle.loads((H/'parameters.pkl').read_bytes());K=d['K'];di=d['D'];z=np.load(H/'point-forecasts.npz')
 with np.load(PREV/'labels'/f'{MISSION}.npz') as raw:
  xy=raw['xy'];prev=raw['prev'];past=raw['past'];assert len(xy)==599
 errors=[];ns=0
 for i in range(0,599,50):
  T=z['decision_s'][i];cut=T-.0025;src=z['source_s'][i];out={}
  for k,fields in [('et',['ev','mat']),('bt',['bv']),('at',['q','legs']),('st',['forces']),('kt',['twist'])]:
   g=d[k]<=cut;out[k]=d[k][g]
   for label in fields:out[label]=d[label][g]
  f=feat(out,np.array([T]));u=xy[i].astype('f8');q=prev[i].astype('f8');mask=past[i];row=lambda y:(4*y+1.5-640)*.000025
  A=at(out,src+row(u[:,1]));C=at(out,np.array([cut]))[0]
  prior_center=d['cam'][100+i]
  P=at(out,prior_center+row(q[:,1]));ray=np.column_stack([cv2.fisheye.undistortPoints(u[:,None],K,di)[:,0],np.ones(len(u))]);proj=lambda x:cv2.fisheye.projectPoints(x[:,None],np.zeros(3),np.zeros(3),K,di)[0][:,0];init=proj(ray)
  oldshift=(proj(np.einsum('nij,nj->ni',np.swapaxes(P,1,2)@A,ray))-u).clip(-160,160)
  residual=u+oldshift-q
  if mask.any():
   nbr=cKDTree(u[mask]).query(u,k=min(4,int(mask.sum())))[1];fill=np.median(residual[mask][nbr].reshape(len(u),-1,2),axis=1)
  else:fill=np.zeros_like(u)
  flow=np.where(mask[:,None],residual,fill)
  for a in ('current','sensor'):
   vec=f['latest'][0]*.0525+predict(m[a],X(f,spec['selected_mode'],a))[0];target=src+.1+row(u[:,1])
   F=C@R.from_rotvec(vec*((target-cut)/.0525)[:,None]).as_matrix()
   ans=u+proj(np.einsum('nij,nj->ni',np.swapaxes(F,1,2)@A,ray))-init+spec['visual_residual_weight']*flow
   er=abs(ans-z['pred_'+a][i]);errors.append(float(er.max()))
  assert f['active'][0]==z['active'][i];ns+=len(u)
 print(ns,max(errors));assert max(errors)<1e-3
 write(H/'verification.json',dict(checked_windows=len(errors)//2,checked_scheduled_vectors=ns,maximum_px480=float(max(errors)),explicit_input='all raw telemetry after cutoff physically removed; only prior/current measured image coordinates and backward flow; no future mask supplied'))
if __name__=='__main__':main()
