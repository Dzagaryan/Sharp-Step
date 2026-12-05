from experiment import *
def main():
 spec=read(H/'FROZEN.json');d=dict(np.load(H/'signals.npz'));tt,_=chrono(d);tr=feat(d,tt);y,r0=angular(d,tt,tr);valid=tr['ok'];best=min([x for x in spec['gyro_val_deg'] if x.startswith('full/')],key=lambda x:spec['gyro_val_deg'][x]);lam=float(best.split('/')[1])
 worlds={arm:fit(X(tr,'full',arm)[valid],(y-r0)[valid],lam) for arm in ('sensor','current','stale')}
 z=np.load(PREV/'labels'/f'{MISSION}.npz');prior=np.load(PREV/'inputs/pre50'/f'{MISSION}.npz');src=d['cam'][101:700];dec=src+.050;end=src+.100;cut=dec-.0025;f=feat(d,dec);held=f['latest']*.0525
 ang={name:held+predict(m,X(f,'full',name)) for name,m in worlds.items()};ang['routed']=np.where(f['active'][:,None],ang['current'],ang['sensor'])
 K,di=d['K'],d['D'];shared=(prior['base']-prior['gyro'])/.7;alpha=spec['visual_residual_weight'];out={n:[] for n in ang}
 for i,xy in enumerate(z['xy']):
  xy=xy.astype('f8');row=(4*xy[:,1]+1.5-640)*.000025;S=src[i]+row;target=end[i]+row;A=at(d,S);C=at(d,np.asarray([cut[i]]))[0]
  rays=np.column_stack([cv2.fisheye.undistortPoints(xy[:,None],K,di)[:,0],np.ones(len(xy))]);proj=lambda x:cv2.fisheye.projectPoints(x[:,None],np.zeros(3),np.zeros(3),K,di)[0][:,0];q=proj(rays)
  for n,a in ang.items():
   future=C@R.from_rotvec(a[i][None,:]*((target-cut[i])/.0525)[:,None]).as_matrix();out[n].append(xy+proj(np.einsum('nij,nj->ni',np.swapaxes(future,1,2)@A,rays))-q+alpha*shared[i])
 np.savez_compressed(H/'full-control.npz',**{f'pred_full_{n}':np.array(v,'f4') for n,v in out.items()},lambda_=lam)
if __name__=='__main__':main()
