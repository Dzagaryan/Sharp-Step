"""Run an unchanged physical preview fork with one of three registered exposure schedules."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "north-star-preview-forks-v1"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("native_fork", SOURCE / "run_case.py")
fork = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fork)


class SlotCamera(fork.ForkPhoton):
    def __init__(self, *args, **kwargs):
        self.slot_rule = os.environ["SHARPSTEP_SLOT_RULE"]
        super().__init__(*args, **kwargs)

    def choose_after_packet(self, cutoff):
        i = len(self.photon.plan)
        center = (i + .5) / 30.
        at_slot = i >= 36 and i % 3 == 0
        use_short = self.slot_rule == "grid" and at_slot
        if self.slot_rule == "command" and at_slot:
            packet = self.observer_plan
            use_short = bool(packet and packet["yaw_rad_s"] != 0 and packet["apply_sim_s"] <= center < packet["end_sim_s"])
        ms = 6 if use_short else 8
        self.bus.event("slot_choice", cutoff, frame_id=i, center_s=center, exposure_ms=ms, mode=self.slot_rule)
        return ms, self.slot_rule


if __name__ == "__main__":
    try:
        fork.v2.scene_v2.install_renderer()
        fork.v2.collect_original = fork.fork_collect.collect
        pipeline = fork.v2.photon_paced
        pipeline.collect = fork.v2.register_physical_world
        pipeline.LivePhoton = SlotCamera
        pipeline.PacedServo = fork.ForkRecorder
        pipeline.main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
