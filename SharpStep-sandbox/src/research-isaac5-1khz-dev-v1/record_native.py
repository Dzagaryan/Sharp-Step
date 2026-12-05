"""Collect a native 1 kHz Go2 physics trajectory with the same 50 Hz actor and telemetry hooks."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "research-isaac5-cpu-v1"
STAND = HERE.parents[1]


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--branch", choices=("steady", "change"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.design = HERE / "design.json"
    protocol = json.loads(args.design.read_text())
    args.seed = protocol["pairs"][0]["seed"]
    args.assets = STAND / "assets/go2-rough"
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, device="cpu")
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2 import rough_env_cfg

    class NativeRateRoughEnv(rough_env_cfg.UnitreeGo2RoughEnvCfg_PLAY):
        def __post_init__(self):
            super().__post_init__()
            self.sim.dt = 1 / protocol["sample_hz"]
            self.decimation = protocol["sample_hz"] // protocol["control_hz"]
            self.sim.render_interval = self.decimation
            self.scene.contact_forces.update_period = self.sim.dt
            self.scene.height_scanner.update_period = self.sim.dt * self.decimation

    source = BASE / "record.py"
    loader = importlib.util.spec_from_file_location("shared_go2_cpu_record", source)
    recorder = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(recorder)
    # Only the environment constructor is specialized. The archived 200 Hz recorder,
    # its callbacks, actor, action/model timing and telemetry schema remain reusable.
    with patch.object(rough_env_cfg, "UnitreeGo2RoughEnvCfg_PLAY", NativeRateRoughEnv):
        recorder.collect(args)
    path = args.output / "metadata.json"
    meta = json.loads(path.read_text())
    meta["provenance"]["time_step_adapter_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta["native_sensor_clock"] = {
        "physics_step_s": 0.001, "imu_updates": "Every physics step via IsaacLab ImuCfg update_period=0",
        "contact_update_s": 0.001, "gait_policy_period_s": 0.02, "height_scan_period_s": 0.02,
        "time_origin": "after a new 2 s warmup, with the same seed and profile as the 200 Hz flat-turn pair",
    }
    path.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
