"""Run the preregistered causal fallback in the fixed PhysX corridor."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"north-star-collider-scene-dev-v1"
sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location("collider_baseline",BASE/"run_case.py")
v2=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
SEARCH=json.loads((HERE/"design.json").read_text())["search"]


class SeekPhoton(v2.ChallengePhoton):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.last_confirmed_id=None
        self.last_confirmed_u=None
        self.last_moving_sign=None
        self.heading_sign=SEARCH["default_direction"]
        self.seeking=False
        self.search_started=None
        self.latest_id=None
        self.decision={}
        self.action_events=[]

    def select_direction(self):
        if self.last_confirmed_u is not None:
            offset=self.last_confirmed_u-SEARCH["center_u_px"]
            if abs(offset)>SEARCH["center_deadband_px"]:
                return 1 if offset<0 else -1
            if self.last_moving_sign is not None:
                return self.last_moving_sign
        return self.heading_sign

    def steer(self,t,base_yaw):
        self.last_yaw=self.previous_visual_yaw
        ordinary=float(v2.TilePhoton.steer(self,t,base_yaw))
        positive=self.awaiting_apply
        newest=self.rows[-1] if self.rows else None
        lost=newest if newest is not None and newest["status"]=="target_lost" else None
        fresh=positive if positive is not None else lost
        if fresh is not None and fresh["frame_id"]==self.latest_id:
            fresh=None
        fresh_id=None
        if fresh is not None:
            fresh_id=fresh["frame_id"]
            self.latest_id=fresh_id
            if fresh["target_u_px"] is None:
                if not self.seeking:
                    self.heading_sign=self.select_direction()
                    self.search_started=None
                self.seeking=True
            else:
                u=float(fresh["target_u_px"])
                if self.last_confirmed_u is not None:
                    delta=u-self.last_confirmed_u
                    if abs(delta)>=SEARCH["minimum_positive_centroid_step_px"]:
                        self.last_moving_sign=-1 if delta>0 else 1
                self.last_confirmed_u=u
                self.last_confirmed_id=fresh_id
                self.seeking=False
                self.search_started=None
        offset=0.
        rule=v2.PROGRAM
        if rule["turn_start_s"]<=t<rule["turn_return_s"]:
            offset=rule["yaw_offset_rad_s"]
        elif rule["turn_return_s"]<=t<rule["end_s"]:
            offset=-rule["yaw_offset_rad_s"]
        search_age=None
        direction=0
        if self.seeking:
            if offset:
                visual=0.
                self.search_started=None
                kind="external_only" if fresh_id is not None else "hold_external"
            else:
                if self.search_started is None:
                    self.search_started=float(t)
                search_age=max(0.,float(t)-self.search_started)
                first=SEARCH["first_half_swing_s"]
                next_leg=SEARCH["succeeding_swing_s"]
                leg=0 if search_age+1.e-9<first else 1+int((search_age-first+1.e-9)//next_leg)
                direction=self.heading_sign*(-1 if leg%2 else 1)
                visual=direction*SEARCH["angle_rate_rad_s"]
                kind="search" if fresh_id is not None else "hold_search"
        else:
            visual=ordinary
            kind="target" if fresh_id is not None else ("hold_target" if self.latest_id is not None else "startup")
        self.previous_visual_yaw=visual
        limit=rule["max_abs_command_rad_s"]
        self.last_yaw=float(max(-limit,min(limit,visual+offset)))
        self.task_command_log.append([float(t),visual,offset,self.last_yaw])
        self.decision={"decision_sim_s":float(t),"frame_id":fresh_id,"source_frame_id":self.latest_id,
            "kind":kind,"source_target_u_px":None if self.seeking else self.last_confirmed_u,
            "visual_yaw_rad_s":visual,"external_offset_rad_s":offset,"heading_sign":int(self.heading_sign),
            "sweep_direction":int(direction),"last_seen_frame_id":self.last_confirmed_id,
            "last_seen_u_px":self.last_confirmed_u,"search_age_s":search_age}
        return self.last_yaw


class SeekRecorder(v2.SceneRecorder):
    def applied(self,t,yaw,action):
        super().applied(t,yaw,action)
        e=dict(self.vision.decision)
        if not e:
            e={"kind":"startup","decision_sim_s":None,"frame_id":None,"source_frame_id":None,
               "source_target_u_px":None,"visual_yaw_rad_s":0.,"external_offset_rad_s":0.,
               "heading_sign":1,"sweep_direction":0,"last_seen_frame_id":None,"last_seen_u_px":None,"search_age_s":None}
        if e["kind"]=="target":
            clock=self.epoch+self.uses[e["frame_id"]]
        else:
            clock=time.monotonic()
        e.update(t=float(t),host_monotonic_s=clock,applied_yaw_rad_s=float(yaw),
                 actor_sha256=hashlib.sha256(action.tobytes()).hexdigest())
        self.vision.action_events.append(e)

    def finish(self):
        super().finish()
        v2.scene_v2.render.write_json(self.vision.output/"action-provenance.json",
           {"clock":"Host monotonic sampled inside actual native motor callback; positive events use identical original PacedServo instant.",
            "events":self.vision.action_events})


if __name__=="__main__":
    try:
        v2.scene_v2.install_renderer()
        v2.photon_paced.LivePhoton=SeekPhoton
        v2.photon_paced.PacedServo=SeekRecorder
        v2.photon_paced.collect=v2.register_physical_world
        v2.photon_paced.main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
