"""Keep independent f48 rechecks behind the completed primary output of the same assignment."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cpu',type=int);p.add_argument('ix',type=int);p.add_argument('n',type=int);a=p.parse_args()
    clips=json.loads((D.parent/'north-star-fast-turn-preview-physics-dev-v1/design.json').read_text())['clips']
    keys=[(s['clip_id'],scene,ms) for s in clips for ms in (8,20) for scene in ('board','natural')]
    remaining={ix for ix in range(len(keys)) if ix%a.n==a.ix}
    while remaining:
        ready=[]
        for ix in sorted(remaining):
            case,scene,ms=keys[ix];name=case+'_'+scene+'_'+str(ms)
            if (D/'deep'/(name+'.json')).is_file():ready.append(ix)
        if not ready:time.sleep(1);continue
        ix=ready[0]
        subprocess.run([sys.executable,str(D/'deep.py'),str(a.cpu),str(ix),'36','--repeat'],check=True);remaining.remove(ix)
