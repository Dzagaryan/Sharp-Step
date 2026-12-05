"""Run the frozen coordinates on the existing native Go2 steering path."""
from pathlib import Path
from unittest.mock import patch
import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import numpy as np
from model import features, inference, observe, prepare

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("frozen_pointing", HERE.parent/"closed-loop-pointing/native.py")
prior = importlib.util.module_from_spec(s)
s.loader.exec_module(prior)
MODES = ("learn_visual", "learn_gyro", "gyro_visual")


def install(mode, response):
    params = json.loads((HERE/"selection.json").read_text())
    learned = mode.startswith("learn_")
    kind = mode.removeprefix("learn_")
    settings = params[kind] if learned else {}
    model = prepare(settings["coefficients"]) if settings.get("model") else None
    class Controller(prior.install(mode)):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.observations = {}
            self.history = []
            self.observation_ns = {}

        def camera_output(self, linear_rgb, index):
            return super().camera_output(linear_rgb*response, index)

        def restored_image(self, job, gyro):
            photo = super().restored_image(job, gyro)
            if learned:
                tic = time.perf_counter_ns()
                ob = observe(photo)
                i = job["index"]
                self.observations[i] = ob
                self.observation_ns[i] = time.perf_counter_ns()-tic
                if ob is not None:
                    np.testing.assert_array_equal(ob[0], self.xy[i])
            return photo

        def steer(self, t, base_yaw):
            tic = time.perf_counter_ns()
            command = super().steer(t, base_yaw)
            source = self.source_id
            if learned and source is not None:
                center = (source+.5)/30.
                if not self.history or self.history[-1][0]!=center:
                    self.history.append((center, self.observations[source]))
                    self.history = self.history[-5:]
                times = self.clock if kind=="gyro" else None
                rates = self.gyro_rates if kind=="gyro" else None
                x, analytic = features(self.history, t, times, rates, kind)
                correction = float(inference(x, model)) if model is not None else 0.
                u = float(analytic[settings["anchor"]] + correction)
                command = self.last_yaw = float(prior.replay.yaw(u))
                self.steering.update(u=u, yaw=command)
            self.steering.update(correction_ns=time.perf_counter_ns()-tic,
                                 feature_image_ns=self.observation_ns.get(source, 0))
            return command
    return Controller


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--design", type=Path, default=HERE/"design.json")
    p.add_argument("--arm", default="fixed20-photon")
    p.add_argument("--assets", type=Path, default=prior.ROOT/"assets/go2-rough")
    args = p.parse_args()
    spec = next(x for x in json.loads(args.design.read_text())["clips"] if x["clip_id"]==args.clip)
    response = np.array(spec.get("camera_response", [1., 1., 1.]))
    try:
        with patch.object(prior.base.photon_servo, "PhotonServo", install(args.mode, response)):
            app = prior.base.native_servo.run(args)
    except BaseException as error:
        if isinstance(error, RuntimeError) and "Unexpected reset at simulator step" in str(error) and prior.live_instance:
            prior.live_instance.save_pointing(str(error))
            traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
