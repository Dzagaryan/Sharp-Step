"""Apply three frozen image treatments to independent GrandTour missions."""
import argparse
import json
import sys
import tarfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from sensors import CACHE, HERE, MISSIONS, PROJ, Reference
from visual import solve

sys.path.insert(0, str(PROJ/"runs/sharpstep-campaign-20261128/photon-first"))
from noisy_rgb import NoisyRGBRestorer, cal


def pose_errors(obs, reference):
    estimate = Rotation.identity() if obs["pose"] is None else Rotation.from_rotvec(obs["pose"])
    ref = Rotation.from_rotvec(reference["pose"])
    return dict(error_deg=float(np.rad2deg((estimate.inv()*ref).magnitude())),
                error_inverse_deg=float(np.rad2deg((estimate.inv()*ref.inv()).magnitude())))


@torch.inference_mode()
def main(tag):
    assert (HERE/"synthetic.json").is_file()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ref = Reference(tag)
    model = NoisyRGBRestorer()
    windows = []
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as arc:
        for start in range(100, 700, 10):
            ids = np.arange(start, start+4)
            physical = ref.window(ids)
            item = dict(tag=tag, start=start, ref=physical)
            if physical["eligible"]:
                images = {arm:[] for arm in ("raw","photon","first_blind")}
                for i in ids:
                    data = np.frombuffer(arc.extractfile(f"hdr_front/{i:06d}.jpeg").read(), "u1")
                    # Decode pixels at archived resolution before area integration.
                    rgb = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    assert rgb.shape == (1280,1920,3)
                    rgb = cv2.cvtColor(cv2.resize(rgb,(480,320),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                    for arm, value in zip(images,(rgb,cal.base_rgb(rgb,True),model(rgb))):
                        images[arm].append(cv2.cvtColor(value,cv2.COLOR_RGB2GRAY))
                item["arms"] = {}
                for arm, imgs in images.items():
                    answer = solve(imgs, ref.k, ref.d)
                    item["arms"][arm] = dict(**answer, **pose_errors(answer,physical))
            windows.append(item)
            if len(windows)%15 == 0:
                print(tag,len(windows),flush=True)
    path = HERE/(tag+".json")
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(windows,indent=1,allow_nan=False)+"\n")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mission",choices=sorted(MISSIONS))
    main(parser.parse_args().mission)

