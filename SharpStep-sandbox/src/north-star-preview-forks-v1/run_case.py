"""Nine short real, paced Physics/Photon branches with an actual preview packet."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"north-star-collider-scene-dev-v1"
sys.path[:0]=[str(HERE),str(BASE)]
spec=importlib.util.spec_from_file_location("fork_v2",BASE/"run_case.py")
v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
import fork_collect
D=json.loads((HERE/"design.json").read_text());CFG=D["preview"]


class PreviewBus:
    def __init__(self):
        self.channels={key:os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC) for key in ("observer","motor")}
        self.packet=None
        self.events=[]

    def event(self,kind,t,**details):
        self.events.append(dict(kind=kind,sim_s=float(t),host_monotonic_s=time.monotonic(),**details))

    def publish_on_tick(self,t):
        if abs(t-CFG["issued_s"])>1e-8 or self.packet is not None:return
        packet={"plan_id":"yaw@1.200","issued_sim_s":float(t),"apply_sim_s":CFG["onset_s"],"end_sim_s":CFG["end_s"],
                "yaw_rad_s":CFG["yaw_magnitudes_rad_s"][os.environ["SHARPSTEP_FORK_REQUEST"]]}
        raw=json.dumps(packet,sort_keys=True,separators=(",",":")).encode("ascii")
        self.packet=packet
        self.event("issued",t,packet=packet,wire_sha256=hashlib.sha256(raw).hexdigest(),nbytes=len(raw))
        for _reader,writer in self.channels.values():
            assert os.write(writer,raw)==len(raw)

    def receive(self,consumer,t,assignment):
        if assignment is not None:return assignment
        reader,_writer=self.channels[consumer]
        try:raw=os.read(reader,2048)
        except BlockingIOError:return None
        decoded=json.loads(raw)
        self.event(consumer+"_received",t,packet=decoded,wire_sha256=hashlib.sha256(raw).hexdigest(),nbytes=len(raw))
        return decoded

    def close(self):
        for sockets in self.channels.values():
            for fd in sockets:os.close(fd)


class ForkPhoton(v2.TilePhoton):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.bus=PreviewBus()
        self.motor_plan=None;self.observer_plan=None
        self.sensor_ledger=[]; self.current_lateral_m_s=0.
        self.actual_target_events=[];self.native_decisions=[];self.current_frame_id=None
        self.strong_sensor_choose=self.photon.choose
        self.photon.choose=self.choose_after_packet

    def choose_after_packet(self,cutoff):
        index=len(self.photon.plan);center=(index+.5)/30
        sensor_ms=8;sensor_reason="common fixed exposure outside the registered decision"
        if index==CFG["registered_index"]:
            sensor_ms,sensor_reason=self.strong_sensor_choose(cutoff)
        known=self.observer_plan
        applicable=known is not None and known["apply_sim_s"]<=center<known["apply_sim_s"]+1/30
        ms=2 if applicable and known["yaw_rad_s"]!=0. else 8
        if index==CFG["registered_index"]:
            rows=[r for r in self.sensor_ledger if r["available_sim_s"]<=cutoff+1.e-10]
            signature=hashlib.sha256(json.dumps([(r["kind"],r["measured_sim_s"],r["available_sim_s"],r["values_sha256"]) for r in rows],separators=(",",":")).encode()).hexdigest()
            self.bus.event("shutter_choice",cutoff,frame_id=index,reference_sim_s=center,chosen_ms=ms,
                sensor_shadow_ms=int(sensor_ms),sensor_shadow_reason=sensor_reason,strict_sensor_signature=signature,
                strict_sensor_packet_count=len(rows),observer_packet=known,
                sensor_family="Original frozen motion_s exposure policy on posture, stance, IMU and joint encoders; no new command plan.")
        return ms,("preview-turn" if ms==2 else "preview-hold" if applicable else "fixed")

    def note_sensor(self,kind,t,delay,parts):
        values=np.ascontiguousarray(np.concatenate([np.asarray(x).reshape(-1) for x in parts]),dtype=np.float32)
        self.sensor_ledger.append(dict(kind=kind,measured_sim_s=float(t),available_sim_s=float(t+delay),
             host_observed_s=time.monotonic(),values_sha256=hashlib.sha256(values).hexdigest()))

    def telemetry(self,t,gyro,acc,q,dq,contacts):
        super().telemetry(t,gyro,acc,q,dq,contacts)
        tick=round(t*200)
        if tick%20==0:self.note_sensor("imu",t,.020,(gyro,acc))
        if tick%4==0:self.note_sensor("joint_encoders",t,.020,(q,dq,contacts))

    def stance(self,t,feet,forces):
        super().stance(t,feet,forces)
        if round(t*200)%2==0:self.note_sensor("stance",t,.005,(feet,forces))

    def update_bus(self,t):
        self.bus.publish_on_tick(t)
        self.observer_plan=self.bus.receive("observer",t,self.observer_plan)
        self.motor_plan=self.bus.receive("motor",t,self.motor_plan)

    def sample(self,t,position,quat,gyro):
        self.update_bus(t)
        return super().sample(t,position,quat,gyro)

    def steer(self,t,base_yaw):
        self.update_bus(t)
        # Reverse no path to sensor-shadow. Compute observations through the real
        # paced pipeline; torque controller consumes the most recently delivered target.
        super().steer(t,base_yaw)
        row=self.awaiting_apply
        self.current_frame_id=None
        if row is not None:
            if row["frame_id"]<CFG["registered_index"]:
                row["status"]="observation_only"
                self.awaiting_apply=None
            else:
                self.current_frame_id=row["frame_id"]
                self.current_lateral_m_s=float(np.clip(-(row["target_u_px"]-250.)/276*.10,-.08,.08))
        elif self.rows and self.rows[-1]["status"]=="target_lost":
            self.current_lateral_m_s=0.
        cmd=self.motor_plan
        # Match integer 50 Hz native ticks; avoid floating representation drift.
        tick=round(t*50)
        executing=cmd is not None and round(cmd["apply_sim_s"]*50)<=tick<round(cmd["end_sim_s"]*50)
        yaw=float(cmd["yaw_rad_s"]) if executing else 0.
        self.last_yaw=yaw
        self.native_decisions.append([float(t),yaw,self.current_lateral_m_s,self.current_frame_id])
        if tick in (60,89,90):
            self.bus.event("motor_tick",t,packet_id=cmd["plan_id"] if cmd else None,in_interval=executing,yaw_rad_s=yaw)
        return yaw


class ForkRecorder(v2.original.AuditedServo):
    def __init__(self,vision):
        super().__init__(vision)
        self.snapshots=[]

    def sample(self,t,position,quat,gyro):
        super().sample(t,position,quat,gyro)
        if any(abs(t-mark)<1.e-8 for mark in (0.,1.10,1.80,3.0)):
            self.snapshots.append(v2.scene_v2.capture_physx_witness(v2.physical_env,t,position,quat))
    def applied(self,t,yaw,action):
        super().applied(t,yaw,action)
        tick=round(t*50)
        if tick in (60,89,90):
            self.vision.bus.event("motor_written",t,yaw_rad_s=float(yaw),actor_sha256=hashlib.sha256(action.tobytes()).hexdigest())
        i=self.vision.current_frame_id
        if i is not None:
            row=dict(frame_id=int(i),sim_s=float(t),host_monotonic_s=self.uses[i]+self.epoch,
                     command_lateral_m_s=self.vision.current_lateral_m_s,command_yaw_rad_s=float(yaw),
                     actor_sha256=hashlib.sha256(action.tobytes()).hexdigest())
            self.vision.actual_target_events.append(row)

    def finish(self):
        super().finish()
        v=self.vision
        case=v.output.parent
        v2.scene_v2.render.write_json(case/"sensor-packet-ledger.json",{"rows":v.sensor_ledger,"scope":"host_observed_s is the recorder callback; available_sim_s includes modeled transport."})
        v2.scene_v2.render.write_json(case/"preview-events.json",{"events":v.bus.events,"motor_command_rows_t_yaw_lateral_frame":v.native_decisions,
            "image_lateral_applied":v.actual_target_events,"interface":"One kernel-backed nonblocking pipe per recipient; packet below PIPE_BUF; strict S has no pipe handle.",
            "planned_stream_frames":90,"prescription":CFG})
        v2.scene_v2.render.write_json(case/"physics-colliders.json",{"usd":self.snapshots[0]["usd"],"rays":self.snapshots[0]["rays"],"snapshots":self.snapshots})
        v.bus.close()


if __name__=="__main__":
    try:
        v2.scene_v2.install_renderer()
        v2.collect_original=fork_collect.collect
        v2.photon_paced.collect=v2.register_physical_world
        v2.photon_paced.LivePhoton=ForkPhoton
        v2.photon_paced.PacedServo=ForkRecorder
        v2.photon_paced.main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
