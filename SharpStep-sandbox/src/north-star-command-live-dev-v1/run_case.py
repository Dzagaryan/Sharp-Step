"""Wall-clock tile camera, frozen optical heads and independent native action trace."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent
WALL=ROOT.parent/"north-star-wall-clock-v1"
sys.path[:0]=[str(WALL),str(ROOT.parents[1]/"control_gs")]
from tile_photon_launcher import TilePhoton,photon_paced
from heads import LiveHead,save_ingress
import photon_servo

spec=importlib.util.spec_from_file_location("native_actor_recorder",ROOT.parent/"north-star-sustained-live-v1/run_case.py")
auditor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)


class InputIsolatedCamera(TilePhoton):
    def __getattribute__(self,name):
        if name=="stance":
            raise AttributeError(name)
        if name=="telemetry" and object.__getattribute__(self,"photon").arm in ("B","A"):
            raise AttributeError(name)
        return super().__getattribute__(name)

    def sample(self,t,camera_position,orientation,_unused_gyro):
        # The outer physical renderer only needs true optical pose. Visual heads receive no gyro here.
        return super().sample(t,camera_position,orientation,None)

    def issued(self,t,body,targets):
        if self.photon.arm=="B":
            self.photon.ingest_body(t,body)
        elif self.photon.arm in ("A","C"):
            self.photon.ingest_motors(t,body,targets)

    def finish(self):
        super().finish()
        save_ingress(self.photon,self.output)


if __name__=="__main__":
    try:
        photon_servo.PhotonServo=LiveHead
        photon_paced.LivePhoton=InputIsolatedCamera
        photon_paced.PacedServo=auditor.AuditedServo
        photon_paced.main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
