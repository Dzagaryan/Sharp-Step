"""Новый внешний поток визуальных команд на неизменном RGB-регуляторе."""
import importlib,importlib.util,json,os,sys,traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'north-star-visual-correction-deadline-dev-v1'
sys.path.insert(0,str(OLD))
s=importlib.util.spec_from_file_location('sharpstep_isolated_cue_camera',OLD/'native.py')
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
D=json.loads((ROOT/'design.json').read_text())
old.D=D
class StreamWorld(old.World):
    def __init__(self,env,probe,stream,count):
        super().__init__(env,probe,'Z',0)
        self.series=stream
    def update(self,t):
        frame=int(np.floor(t*30+1e-10))
        self.probe=frame;self.count=1
        self.given=self.series[min(frame,len(self.series)-1)]
        super().update(t)
old.World=StreamWorld


class Camera(old.Camera):
    def finish(self):
        self.noise.close()
        assert len(self.frames)==72 and len(self.receipts)==120
        np.savez_compressed(self.out/'images.npz',raw=np.array(self.raw),enhanced=np.array(self.enh))
        np.savez(self.out/'actors.npz',time_s=[q['actual_sim_s'] for q in self.receipts],raw_actor=np.array(self.actors),joint_target=np.array(self.joints),body_request=np.array(self.cmds))
        old.save(self.out/'branch.json',dict(frames=self.frames,applied=self.receipts,material=self.world.history,usd_physx=self.world.bounds))


def main(rt,arm):
    assert [rt,arm] in D['assignments']
    route=next(z for z in D['clips'] if z['clip_id']==rt)
    out=ROOT/'cases'/f'{rt}-{arm}';assert not (out/'branch.json').exists()
    old.install()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    from motions_isaac import collect
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    cam=Camera(out,route,route['stream'],0,arm)
    def build(cfg):
        old.scene_v2.add_colliders(cfg);cam.env=factory(cfg);return cam.env
    with patch.object(envs,'ManagerBasedRLEnv',build):collect(SimpleNamespace(clip=rt,output=out/'physics',assets=ROOT.parents[1]/'assets/go2-rough',design=ROOT/'design.json'),cam)
    cam.finish()
if __name__=='__main__':
    try:main(sys.argv[1],sys.argv[2])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
