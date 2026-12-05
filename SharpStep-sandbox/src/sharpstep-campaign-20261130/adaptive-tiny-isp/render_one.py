import os,subprocess,sys,types,fcntl
from shared import D,ident,np
if __name__=='__main__':
    i,core=map(int,sys.argv[1:]);os.sched_setaffinity(0,{core});key=ident(i)
    root=D/'test/render-locks';root.mkdir(parents=True,exist_ok=True);resource=(root/key).open('a')
    try:fcntl.flock(resource,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    if (D/'data/test'/key/'done.json').exists():sys.exit(0)
    subprocess.run([sys.executable,str(D/'standard_only.py'),str(i)],check=True)
    def reuse(key,t,seed,f):
        with np.load(D/'test/normal-cache'/key/f'{f}.npz') as ar:
            assert abs(float(ar['t'])-t)<1e-10
            return ar['raw'],ar['sharp']
    sys.modules['standard']=types.SimpleNamespace(camera=lambda k,s,t,p,q:k,standard=reuse)
    from generate import prepare
    prepare(('test',i,core))
