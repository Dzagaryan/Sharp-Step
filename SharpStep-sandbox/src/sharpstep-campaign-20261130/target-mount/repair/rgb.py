from replay import *
def run(lane,n,split):
    src=HOLD if split=='opened' else D/'confirm'
    for k,(sp,peers) in enumerate(cases(src)):
        if k%n!=lane:continue
        dst=D/split/'rgb'/(sp['clip_id']+'.json')
        if dst.exists():continue
        ap=D/split/'angles'/(sp['clip_id']+'.npz')
        while not ap.exists():time.sleep(.4)
        c=Case(src,sp,peers);z=np.load(ap);stage=Stage(z['p0'],z['r0'],sp['scene_seed']);rows=[]
        for load in ('dedicated','contended'):
            for tag in ('base','plan','gyro','oracle'):
                img,ref,uv=stage.observation(c,z['t'],z[load+'_'+tag],z['centers'][2:],.020)
                for i,(b,r,xx) in enumerate(zip(img,ref,uv)):
                    for vv in measure(b,r,xx,200,np.random.default_rng(sp['scene_seed']+1009*i)):
                        rows.append(dict(load=load,label=tag,frame=i,**vv))
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=rows))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
