"""Development visual feedback for a simulated walking Go2, using delivered RGB and sensor history."""
from __future__ import annotations

from collections import deque
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from render import CX, CY, FX, H, W, Renderer, to_uint8


class ServoVision:
    """A GS camera and an image-based steering controller clocked by the real PhysX loop."""

    def __init__(self, output, seed, mode, frame_count, imu_hz=10, imu_delay_ms=20,
                 extra_delay_ms=0, subframes=48, probe_frame=None, probe_min_age_ms=0, trace_only=False):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed, self.mode = seed, mode
        self.frame_count = frame_count
        self.imu_period = 1 / imu_hz
        self.imu_delay = imu_delay_ms / 1000
        self.extra_delay = extra_delay_ms / 1000
        self.subframes = subframes
        self.target_centers = []
        self.probe_frame = probe_frame
        self.probe_min_age = probe_min_age_ms / 1000
        self.trace_only = trace_only
        self.next_imu = 0.
        self.poses = deque(maxlen=18)
        self.imu = []
        self.command = []
        self.camera = None
        self.next_frame = 0
        self.rows, self.applied_rows = [], []
        self.pending = deque()
        self.awaiting_apply = None
        self.last_yaw = 0.
        self.service_free = 0.
        self.raw_frames, self.targets, self.depths, self.outputs = [], [], [], []
        self.origins, self.orientations = [], []
        self.grid_y, self.grid_x = np.indices((H, W), dtype=np.float32)
        self.x = (self.grid_x-CX)/FX
        self.y = (self.grid_y-CY)/FX
        cv2.setNumThreads(1)

    def sample(self, t, position, quat, gyro):
        self.poses.append((t, position, quat))
        self.prepare_exposures(t)
        if t + 1e-9 >= self.next_imu:
            self.imu.append((t+self.imu_delay, t, np.asarray(gyro).copy()))
            self.next_imu += self.imu_period
        self.evaluate_ready(t)
        if self.next_frame >= self.frame_count:
            return
        center = (self.next_frame + .5)/30
        if t < center - 1e-9:
            return
        half_exposure = self.exposure_ms(self.next_frame) / 2000.
        if t+1e-9 < center+half_exposure:
            return
        samples = list(self.poses)
        clocks = np.array([p[0] for p in samples])
        positions = np.stack([p[1] for p in samples])
        quats = np.stack([p[2] for p in samples])
        if clocks[0] > center-half_exposure or clocks[-1] < center+half_exposure-1e-9:
            raise ValueError(f"Exposure {self.next_frame} is outside physics samples {clocks}")
        times = center+np.r_[0., ((np.arange(self.subframes)+.5)/self.subframes-.5)*(2*half_exposure)]
        origins = np.column_stack([np.interp(times, clocks, col) for col in positions.T])
        rotations = Slerp(clocks, Rotation.from_quat(quats[:, [1,2,3,0]]))(times).as_matrix()
        if self.camera is None:
            self.camera = Renderer.from_pose(origins[0], rotations[0], self.seed, True)
        self.camera.paint(origins[0], rotations[0])
        if not self.trace_only:
            self.targets.append(to_uint8(self.camera.linear))
            self.depths.append(self.camera.depth.copy())
        box_x = np.where(self.camera.ids == 3)[1]
        self.target_centers.append(float(box_x.mean()) if box_x.size else np.nan)
        self.origins.append(origins[0])
        self.orientations.append(rotations[0])
        accum = np.zeros((H,W,3), dtype=np.float64)
        for pos, rot in zip(origins[1:], rotations[1:]):
            self.camera.paint(pos,rot)
            accum += self.camera.linear
        raw = self.camera_output(accum/self.subframes, self.next_frame)
        if not self.trace_only:
            self.raw_frames.append(raw)
        self.process(self.next_frame, center, raw)
        self.next_frame += 1
        self.evaluate_ready(t)

    def prepare_exposures(self, t):
        pass

    def exposure_ms(self, index):
        return 20.

    def camera_output(self, linear_rgb, index):
        return to_uint8(linear_rgb)

    def restored_image(self, job, gyro):
        return job["raw"] if self.mode in ("raw", "disabled") else self.correct(job["raw"], gyro)

    @staticmethod
    def find_box(image):
        # The steering target is the orange box. No simulator mask or depth enters detection.
        r, g, b = cv2.split(image)
        mask = np.asarray((r >= 90) & (cv2.subtract(r,g) >= 36) &
                          (cv2.subtract(g,b) >= 25), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return None
        best = 1 + int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        if stats[best,cv2.CC_STAT_AREA] < 80:
            return None
        return float(centers[best,0])

    def correct(self, raw, gyro):
        # First-order inverse of the GS exposure average for estimated rotational motion.
        wx, wy, wz = -gyro[1], -gyro[2], gyro[0]
        dx = (FX*.010*(self.x*self.y*wx-(1+self.x**2)*wy+self.y*wz)).astype('f4')
        dy = (FX*.010*((1+self.y**2)*wx-self.x*self.y*wy-self.x*wz)).astype('f4')
        a = cv2.remap(raw,self.grid_x+dx,self.grid_y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(raw,self.grid_x-dx,self.grid_y-dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        mean = cv2.addWeighted(a,.5,b,.5,0)
        return cv2.addWeighted(raw,1.32,mean,-.32,0)

    def process(self, index, center, raw):
        ready = center + self.exposure_ms(index) / 2000.
        # IMU sample times are uniform in this pilot, independent of the future physics poses.
        wait = 0.
        if self.mode == "sensor_wait25":
            next_measure = math.ceil((ready-1e-10)/self.imu_period)*self.imu_period
            wait = min(.025, max(0., next_measure + self.imu_delay - ready))
        self.pending.append({"index":index,"center":center,"ready":ready,"cutoff":ready+wait,
                             "raw":raw,"evaluated":False})

    def evaluate_ready(self, t):
        for job in self.pending:
            if job["evaluated"] or job["cutoff"] > t+1e-9:
                continue
            mode = self.mode
            start = time.perf_counter_ns()
            imu = next((p for p in reversed(self.imu) if p[0]<=job["cutoff"]+1e-9),None)
            issued = next((p for p in reversed(self.command) if p[0]<=job["ready"]+1e-9),None)
            gyro = np.array(imu[2],dtype=float) if imu is not None else np.zeros(3)
            if mode == "commands":
                gyro = np.array([0.,0.,issued[1] if issued else 0.])
            elif mode == "fusion" and imu is not None and issued is not None:
                previous = next((p for p in reversed(self.command) if p[0]<=imu[1]+1e-9),None)
                if previous is not None:
                    gyro[2] += .70*(issued[1]-previous[1])
            out = self.restored_image(job, gyro)
            u = self.find_box(out)
            elapsed = (time.perf_counter_ns()-start)/1e9
            # The simulator pauses during rendering/CPU work. Advance the modelled service
            # clock by actual measured processing time, then use the result only at a later tick.
            service_start = max(t, self.service_free, job["cutoff"])
            self.service_free = service_start+elapsed
            emitted = self.service_free+self.extra_delay
            row = {"frame_id":job["index"],"center_s":job["center"],"ready_s":job["ready"],
                   "exposure_ms":self.exposure_ms(job["index"]), "cutoff_s":job["cutoff"],"service_start_s":service_start,"measured_service_ms":elapsed*1000,
                   "output_s":emitted,"imu_measured_s":imu[1] if imu else None,
                   "last_command_s":issued[0] if issued else None,"target_u_px":u,"used_s":None,
                   "yaw_command_rad_s":None,"status":"pending"}
            job.update(evaluated=True,output=emitted,row=row)
            self.rows.append(row)
            if not self.trace_only:
                self.outputs.append(out)

    def steer(self, t, base_yaw):
        self.evaluate_ready(t)
        eligible = []
        while self.pending and self.pending[0]["evaluated"] and self.pending[0]["output"] <= t+1e-9:
            job = self.pending[0]
            if job["index"] == self.probe_frame:
                if t + 1e-9 < job["center"] + self.probe_min_age:
                    break
                eligible.append(self.pending.popleft()["row"])
                break
            eligible.append(self.pending.popleft()["row"])
        for row in eligible[:-1]:
            row["status"] = "superseded"
        if eligible:
            row = eligible[-1]
            if self.mode == "disabled" or row["target_u_px"] is None:
                row["status"] = "disabled" if self.mode == "disabled" else "target_lost"
                self.last_yaw = base_yaw
            else:
                self.last_yaw = float(np.clip(-2.4*(row["target_u_px"]-250.)/FX,-.7,.7))
                self.awaiting_apply = row
        return self.last_yaw

    def applied(self,t,yaw,action):
        self.command.append((t,yaw))
        if self.awaiting_apply is not None:
            row = self.awaiting_apply
            if abs(yaw-self.last_yaw)>1e-5 or t+1e-8 < row["output_s"]:
                raise ValueError("Applied command does not correspond to a delivered image")
            row.update(used_s=t,yaw_command_rad_s=yaw,status="used")
            self.applied_rows.append({"frame_id":row["frame_id"],"t":t,"yaw":yaw,
                                      "action_sha256":hashlib.sha256(np.asarray(action).tobytes()).hexdigest()})
            self.awaiting_apply = None

    def finish(self):
        if len(self.rows)!=self.frame_count or (not self.trace_only and len(self.outputs)!=self.frame_count):
            raise RuntimeError(f"Incomplete capture {len(self.rows)}/{self.frame_count}")
        for row in self.rows:
            if row["status"]=="pending":
                row["status"]="end_of_run"
        from render import save_npz, write_json
        arrays = {"origin": np.array(self.origins), "rotation": np.array(self.orientations),
                  "box_center_x": np.array(self.target_centers)}
        if not self.trace_only:
            arrays.update(raw=np.array(self.raw_frames), output=np.array(self.outputs),
                          target=np.array(self.targets), depth_z_m=np.array(self.depths))
        save_npz(self.output / "frames.npz", arrays)
        write_json(self.output/"controller.json",{"seed":self.seed,"mode":self.mode,"frame_count":self.frame_count,
            "subframes":self.subframes, "extra_delay_ms":self.extra_delay*1000,"imu_period_s":self.imu_period,
            "rows":self.rows,"applied":self.applied_rows, "probe_frame":self.probe_frame,
            "probe_min_age_ms":self.probe_min_age*1000, "imu_delay_s":self.imu_delay,"scene":self.camera.scene})
