"""A causal exposure scheduler and pose-conditioned CPU decoder used by the live Go2."""
from collections import deque
import hashlib
import importlib.util
from pathlib import Path
import time

import numpy as np
from render import to_uint8, write_json
from visual_servo import ServoVision

STAND = Path(__file__).resolve().parents[1]
FITS = STAND / "runs/research-gs-active-exposure-v1/capture-fits.npz"
CAMERA = STAND / "runs/research-shutter-policy-dev-v1/evaluate.py"
spec = importlib.util.spec_from_file_location("sharpstep_trained_camera", CAMERA)
camera_policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camera_policy)


class ActiveServoVision(ServoVision):
    def __init__(self, *args, capture, restoration, light, **kwargs):
        super().__init__(*args, **kwargs)
        from servo_motion import ServoMotion
        from stream_restore_gs import FastGSDecoder
        self.motion = ServoMotion()
        self.decoder = FastGSDecoder()
        self.capture, self.restoration, self.light = capture, restoration, light
        self.plan = {}
        self.camera_imu, self.feet, self.body = (deque(maxlen=256) for _ in range(3))
        self.shutters = np.array([2, 8, 16])
        with np.load(FITS) as f:
            self.fits = {mode:[f[f"{light}_{mode}_{i}"] for i in range(4)] for mode in ("sensors","both")}
            self.startup_exposure = int(f[f"{light}_fixed"])
        self.restoration_mode = "C_joint" if restoration.startswith("fusion") else "S_joint"
        self.source_sha256 = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (FITS, CAMERA, STAND/"runs/go2-gs-stream-benchmark-v1/fast-weights.npy",
                               Path(__file__), Path(__file__).with_name("visual_servo.py"),
                               Path(__file__).with_name("servo_motion.py"))}

    def telemetry(self, t, gyro, acc, q, dq, contacts):
        self.motion.telemetry(t, gyro, acc, q, dq, contacts)
        if round(t*200) % 20 == 0:
            self.camera_imu.append((t,t+.020,np.r_[gyro, acc]))

    def stance(self, t, feet, forces):
        if round(t*200) % 2 == 0:
            self.feet.append((t,t+.005,np.r_[np.ravel(feet),np.ravel(forces)]))

    def issued(self, t, body, joints):
        self.motion.issued(t, body, joints)
        self.body.append((t,t,np.asarray(body).copy()))

    def choose(self, lock):
        if self.capture.startswith("fixed"):
            return int(self.capture[5:]), "fixed"
        streams = []
        for buffer in (self.camera_imu, self.feet, self.body):
            prefix = [p for p in buffer if p[1] <= lock+1e-9]
            if len(prefix) < 2 or prefix[0][1] > lock-.100+1e-9:
                return self.startup_exposure, "startup-fixed"
            times = np.asarray([p[0] for p in prefix])
            streams.append(camera_policy.SensorStream(np.asarray([p[2] for p in prefix]), times,
                                                       times, np.asarray([p[1] for p in prefix])))
        sen,cmd = camera_policy.input_blocks(*streams,[lock], np.array([.15,0,.15]))
        mode = "sensors" if self.capture == "sensor" else "both"
        value = camera_policy.predict(camera_policy.features(sen,cmd,mode),self.fits[mode])
        return int(self.shutters[np.argmin(value[0])]), mode

    def prepare_exposures(self, t):
        while len(self.plan) < self.frame_count:
            i = len(self.plan)
            center = (i+.5)/30
            lock = np.floor((center-.020)*200+1e-8)/200.
            if t < lock-1e-8:
                break
            start = time.perf_counter_ns()
            value, reason = self.choose(lock)
            capture_cost = (time.perf_counter_ns()-start)/1e9
            service_start = max(t,self.service_free)
            commit = service_start + capture_cost
            if i == 0 and reason in ("fixed","startup-fixed"):
                commit = lock  # preset prior to the camera stream, independent of any packet
            if commit > center - .010 + 1e-8:
                value,reason = self.startup_exposure,"missed-programming-fallback"
            self.service_free = max(self.service_free,service_start+capture_cost)
            pose = None
            if self.restoration.endswith("_pre"):
                start = time.perf_counter_ns()
                pose = self.motion.predict(center,lock,mode=self.restoration_mode)
                self.service_free += (time.perf_counter_ns()-start)/1e9
            self.plan[i] = {"exposure_ms":value,"center_s":center,"lock_s":float(lock),"commit_s":commit,
                            "capture_cost_ms":capture_cost*1000,"selection":reason,"pose":pose,
                            "pose_computed_s":self.service_free if pose is not None else None}
            if len(self.plan) == self.frame_count:
                break

    def exposure_ms(self, index):
        return self.plan[index]["exposure_ms"]

    def camera_output(self, linear_rgb, index):
        ms = self.exposure_ms(index)
        photons = self.light * ms/8.
        shot, read = [np.random.default_rng(seq) for seq in np.random.SeedSequence(
            [self.seed, index, self.light, ms]).spawn(2)]
        noisy = shot.poisson(photons*linear_rgb) + read.normal(0.,3.,linear_rgb.shape)
        return to_uint8(noisy/photons)

    def restored_image(self, job, gyro):
        if self.restoration == "raw":
            return job["raw"]
        plan = self.plan[job["index"]]
        pose = plan["pose"]
        if pose is None:
            pose = self.motion.predict(job["center"],job["cutoff"],mode=self.restoration_mode)
        knots = np.linspace(-1.,1.,5)
        target = knots * plan["exposure_ms"]/20.
        partial = np.stack([np.interp(target,knots,part) for part in pose.T],axis=1).astype("f4")
        return self.decoder.restore(job["raw"],partial)

    def finish(self):
        super().finish()
        write_json(self.output/"active-camera.json",{"capture":self.capture,"restoration":self.restoration,
            "electrons_white_at_8ms":self.light,"source_sha256":self.source_sha256,
            "imu_hz":10,"imu_transport_ms":20,"contact_hz":100,"contact_transport_ms":5,
            "frames":[{k:v for k,v in row.items() if k!="pose"} for row in self.plan.values()]})
