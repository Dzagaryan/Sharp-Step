"""Use the registered Photon pipeline and record every applied actor output for independent audit."""
from pathlib import Path
import os
import sys
import traceback

import numpy as np

WALL = Path(__file__).resolve().parent.parent / "north-star-wall-clock-v1"
sys.path.insert(0, str(WALL))
from tile_photon_launcher import TilePhoton, photon_paced


class AuditedServo(photon_paced.PacedServo):
    def __init__(self, vision):
        super().__init__(vision)
        self.applied_times = []
        self.applied_actor_values = []

    def applied(self, t, yaw, action):
        super().applied(t, yaw, action)
        self.applied_times.append(t)
        self.applied_actor_values.append(action.copy())

    def finish(self):
        super().finish()
        np.savez(self.vision.output / "all-actor-applications.npz",
                 applied_sim_s=np.asarray(self.applied_times),
                 raw_actor_12=np.stack(self.applied_actor_values))


if __name__ == "__main__":
    try:
        photon_paced.LivePhoton = TilePhoton
        photon_paced.PacedServo = AuditedServo
        photon_paced.main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
