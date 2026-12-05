"""Generate evaluator depth/poses on old VAL, verifying against its archived sharp image."""
from layout import *
import importlib.util,sys
import concurrent.futures, select
sys.path.insert(0,str(D.parent))
import development as dev
def main():
    ref=dev.bank.reference;opt=dev.bank.optics;ref.area.HERE=D
    cases={v['clip_id']:v for v in __import__('json').loads((SRC/'design.json').read_text())['clips']}
    for i in range(31,46):
        key=f'{i:04d}';cam=ref.Renderer(SRC/'motion'/(key+'.npz'),cases[key]['scene_seed'],True)
        ref.area.correct(cam,key);cam.call=opt.fast_sharp()
        for start in [38,98]:
            dst=D/'val-geometry'/key/f'{start}.npz'
            if dst.exists():continue
            with np.load(SRC/'images'/key/f'{start}.npz') as ar:
                ts=ar['centers'][-12:];sharp=ar['sharp'][-12:][0]
            np.testing.assert_array_equal(ref.to_uint8(opt.integrated(cam,cam.poses,ts[0],0)),sharp)
            pos,rot=cam.poses(ts);depth=[]
            for p,r in zip(pos,rot):cam.paint(p,r);depth.append(cam.depth.copy())
            dst.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst,pos=pos,rot=rot,depth=depth)
        print(key,flush=True)
if __name__=='__main__':main()
