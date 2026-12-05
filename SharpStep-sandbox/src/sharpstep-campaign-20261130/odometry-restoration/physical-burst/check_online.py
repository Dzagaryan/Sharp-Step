from paced import *
def main():
    os.sched_setaffinity(0,{2,4,6});torch.set_num_threads(3);cv2.setNumThreads(3)
    bank=pm.nn.weights(841135,['motion']);prior=io.read(OLD/'prior.json');ds=io.read(P/'design.json');ans={}
    for ride in ('short','long'):
        w=ds[ride][0];d,rig=io.info(ride);data,target,ts,packs=rawdata(ride,w,'extra');ends=np.array([p[-1] for p in packs]);r=np.stack([a[-1] for a in data])
        shape(*r.shape[1:3]);cam=Camera(rig['K'],rig['fB']);sen=Sensor(d,rig,ts,prior);pose=sen.query(ts[ends]);_,ra=sen.query(ts[ends]-.008)
        g=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-pm.GRID),0,255)).astype('u1') for a,b in zip(ra,pose[1])])
        op=OnlineVideo(cam,pose,g,bank);live=np.stack([op.run(a,j) for j,a in enumerate(r)])
        bat,_,_=full_video(r,cam,pose,g,200,bank);delta=live.astype(int)-bat
        arr=score(live,target)['all']['sse'];prev=io.read(P/'scores'/ride/'0-0.json')['results']['200-video']['all']['sse']
        err=(10*np.log10(np.array(prev)/arr));ans[ride]=dict(RGB_max=int(np.abs(delta).max()),RGB_different=int((delta!=0).sum()),RGB_fraction=float((delta!=0).mean()),dB_discrepancy=float(np.mean(err)))
        assert abs(np.mean(err))<.005
    io.write(P/'online-check.json',ans)
if __name__=='__main__':main()
