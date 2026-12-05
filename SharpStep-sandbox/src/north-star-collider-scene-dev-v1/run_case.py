"""Run the unchanged Photon candidate/sensor, with a shared fixed-world optical and PhysX scene."""
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import scene_v2

REFERENCE=HERE.parent/"north-star-sustained-live-v1"
import importlib.util
spec=importlib.util.spec_from_file_location("sustained_actor_audit",REFERENCE/"run_case.py")
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
from tile_photon_launcher import TilePhoton, photon_paced

physical_env=None
collect_original=photon_paced.collect
PROGRAM=scene_v2.DESIGN["challenge"]


def register_physical_world(args, recorder):
    from importlib import import_module
    env_module=import_module("isaaclab.envs")
    native_factory=env_module.ManagerBasedRLEnv
    def make_env(cfg):
        global physical_env
        scene_v2.add_colliders(cfg)
        physical_env=native_factory(cfg)
        return physical_env
    with patch.object(env_module,"ManagerBasedRLEnv",make_env):
        collect_original(args, recorder)


class ChallengePhoton(TilePhoton):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.previous_visual_yaw=self.last_yaw
        self.task_command_log=[]

    def steer(self,t,base_yaw):
        self.last_yaw=self.previous_visual_yaw
        self.previous_visual_yaw=super().steer(t,base_yaw)
        offset=0.
        if PROGRAM["turn_start_s"]<=t<PROGRAM["turn_return_s"]:
            offset=PROGRAM["yaw_offset_rad_s"]
        elif PROGRAM["turn_return_s"]<=t<PROGRAM["end_s"]:
            offset=-PROGRAM["yaw_offset_rad_s"]
        limit=PROGRAM["max_abs_command_rad_s"]
        self.last_yaw=float(max(-limit,min(limit,self.previous_visual_yaw+offset)))
        self.task_command_log.append([float(t),float(self.previous_visual_yaw),offset,self.last_yaw])
        return self.last_yaw


class SceneRecorder(original.AuditedServo):
    def __init__(self,vision):
        super().__init__(vision)
        self.physical_snapshots=[]

    def sample(self,t,position,quat,gyro):
        super().sample(t,position,quat,gyro)
        if any(abs(t-target)<1.e-9 for target in (0.,10.,20.,30.)):
            started=time.monotonic()
            data=scene_v2.capture_physx_witness(physical_env,t,position,quat)
            data["audit_cpu_wall_ms"]=1000*(time.monotonic()-started)
            self.physical_snapshots.append(data)
            first=self.physical_snapshots[0]
            scene_v2.render.write_json(self.vision.output.parent/"physics-colliders.json",
                {"usd":first["usd"],"rays":first["rays"],"snapshots":self.physical_snapshots})
    def finish(self):
        super().finish()
        scene_v2.render.write_json(self.vision.output/"task-yaw.json",
                 {"columns":["native_s","image_based_yaw_rad_s","prescribed_offset_rad_s","applied_yaw_request_rad_s"],
                  "rows":self.vision.task_command_log})


if __name__=="__main__":
    try:
        scene_v2.install_renderer()
        photon_paced.LivePhoton=ChallengePhoton
        photon_paced.PacedServo=SceneRecorder
        photon_paced.collect=register_physical_world
        photon_paced.main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
