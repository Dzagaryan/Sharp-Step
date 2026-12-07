"""Best possible center-to-actuation age for a centered causal camera and two native clocks."""
import json
from pathlib import Path

import numpy as np

from render import write_json

STAND=Path(__file__).resolve().parents[1]
root=STAND/"runs/north-star-native-clock-v1"
results=[]
for hz in (200,1000):
    for phase_ms in (-2,0,2,10):
        centers=(np.arange(36)+.5)/30+phase_ms/1000
        for ms in (0,2,8,16,20):
            # For zero duration a center pose can be sampled on the physics grid.
            close=centers+ms/2000
            physics=np.ceil(close*hz-1.e-10)/hz
            # A strictly positive service cannot finish on the controller tick at the
            # very same instant as the provider callback on this synchronous loop.
            applied=(np.floor(physics*50+1.e-9)+1)/50
            ages=(applied-centers)*1000
            results.append({"physics_hz":hz,"camera_phase_ms":phase_ms,"exposure_ms":ms,
                    "ideal_service_p95_ms":round(float(np.quantile(ages,.95,method="inverted_cdf")),6),
                    "per_frame_age_ms":np.round(ages,6).tolist()})
write_json(root/"tick-bound.json",{"assumptions":"Every frame uses actual pose brackets through the centered GS close. The single synchronous camera callback releases at a native physics tick. A positive CPU service is required before a 50Hz joint action. Lower bound ignores service duration, queues and collisions. Does not constrain an independent asynchronous physical camera or a different trigger phase.",
          "computed":results})
