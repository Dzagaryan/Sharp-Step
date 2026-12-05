import importlib,json,os,sys,traceback
from types import SimpleNamespace
from unittest.mock import patch
from camera import Camera,ROOT
from world import configure,make_scene
def main(route_id,kind,arm,cohort):
    d=json.loads((ROOT/'design.json').read_text());assert [route_id,kind,arm] in d['assignments']
    route=next(r for r in d['clips'] if r['clip_id']==route_id);route=dict(route,kind=kind);out=ROOT/cohort/f'{route_id}-{kind}-{arm}'
    configure(d)
    from isaaclab.app import AppLauncher
    application=AppLauncher(headless=True,device='cpu')
    import torch,cv2
    torch.set_num_threads(1);cv2.setNumThreads(1)
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    from phased_collector import collect
    rec=Camera(d,route,arm,out)
    def build(cfg):
        make_scene(cfg,d);rec.env=factory(cfg=cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',build):
        collect(SimpleNamespace(clip=route_id,assets=ROOT.parents[1]/'assets/go2-rough',output=out/'physics',design=ROOT/'design.json'),rec)
    rec.finish()
if __name__=='__main__':
    try:main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
