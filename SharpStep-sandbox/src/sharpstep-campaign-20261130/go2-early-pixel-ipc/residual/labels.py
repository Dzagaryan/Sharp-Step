from common import *
from concurrent.futures import ProcessPoolExecutor
def worker(args):
    split,i=args;os.sched_setaffinity(0,{[16,18,20,22][i]});cv2.setNumThreads(1)
    if split=='test':assert read(OUT/'GATE.json')['passed']
    ws=windows(split)[i::4];d,K=source_data();_,rig=rigdata();arch=archive();dest=OUT/'records'/split;dest.mkdir(exist_ok=True,parents=True)
    for w in ws:
        j=w['j'];path=dest/f'{j}.npz'
        if path.is_file():continue
        im=images(w,arch);ix,uv=assign_fast(im[0][0]);p=observed(im[0][0],im[1][0],uv,w['t'][1],w['t'][2],w['clock'],d,K)
        st0,stn=stereo(im[0],rig),stereo(im[1],rig)
        np.testing.assert_array_equal(st0['x'][ix],uv)
        labels={}
        for h,pos in ((20,2),(50,3)):
            i2,y=reference_from_previous(ix,uv,st0,stn,stereo(im[pos],rig),rig)
            labels['ids'+str(h)]=i2;labels['obs'+str(h)]=y
        np.savez_compressed(path,past_id=ix,past_uv=uv,**p,**labels)
    print(split,i,len(ws),flush=True)
if __name__=='__main__':
    split=sys.argv[1]
    with ProcessPoolExecutor(4) as pool:list(pool.map(worker,[(split,i) for i in range(4)]))
