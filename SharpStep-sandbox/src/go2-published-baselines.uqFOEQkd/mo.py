"""Run Mo et al.'s pretrained rolling-shutter correction on the calibrated Go2 frames."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import tensorflow as tf
from keras import Model

from published import camera_matrix, imu_at


HERE = Path(__file__).resolve().parent
WINDOW = HERE / "unrolling/network"
sys.path.insert(0, str(WINDOW))
from helpers import getFlow
from RsDepthNet import RsDepthNet
from RsPoseNet import RsPoseNet


def recenter(poses):
    """Change the reference from the first scan line to the temporal center."""
    batch, rows, _ = poses.shape
    center = poses[:, rows // 2 - 1:rows // 2 + 1].mean(axis=1)
    middle = Rotation.from_rotvec(center[:, 3:]).as_matrix().transpose(0, 2, 1)
    matrices = Rotation.from_rotvec(poses[..., 3:].reshape(-1, 3)).as_matrix().reshape(batch, rows, 3, 3)
    rotation = Rotation.from_matrix((middle[:, None] @ matrices).reshape(-1, 3, 3)).as_rotvec()
    relative = np.einsum("nij,nsj->nsi", middle, poses[..., :3] - center[:, None, :3])
    return np.concatenate((relative, rotation.reshape(batch, rows, 3)), axis=-1).astype("f4")


def rectify(frame, flow):
    """Use the author's RS→GS flow inversion and interpolation at native resolution."""
    height, width = frame.shape[:2]
    low_height, low_width = flow.shape[:2]
    flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
    flow *= (width / low_width, height / low_height)
    y, x = np.indices((height, width), dtype=np.float32)
    u = np.clip((x + flow[..., 0] + .5), 0, width - 1).astype("i4")
    v = np.clip((y + flow[..., 1] + .5), 0, height - 1).astype("i4")
    destination = v * width + u
    inverse = np.full((height * width, 2), np.nan, dtype="f4")
    inverse[destination.ravel()] = -flow.reshape(-1, 2)
    inverse = inverse.reshape(height, width, 2)
    du = pd.DataFrame(inverse[..., 0]).interpolate().to_numpy()
    dv = pd.DataFrame(inverse[..., 1]).interpolate().to_numpy()
    return cv2.remap(frame, x + du, y + dv, cv2.INTER_LINEAR)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    selection = json.loads((HERE / "selection.json").read_text())
    rows, cols = 256, 320
    camera = selection["camera"]
    readout = camera["readout_ms"] / 1000
    intrinsic = camera_matrix(camera["height"], camera["width"])
    for axis, resize in enumerate((cols / camera["width"], rows / camera["height"])):
        intrinsic[axis, axis] *= resize
        intrinsic[axis, 2] = (intrinsic[axis, 2] + .5) * resize - .5
    params = {"img_shape": (rows, cols), "cam": intrinsic.astype("f4"),
              "lut": np.broadcast_to(np.arange(rows, dtype="i4")[:, None], (rows, cols)).copy()}
    cv2.setNumThreads(1)
    depth = RsDepthNet(params).model
    pose = RsPoseNet(params).model
    depth.load_weights(WINDOW / "checkpoints/model_depth.hdf5")
    pose.load_weights(WINDOW / "checkpoints/model_rspose_yy.hdf5")
    image_pose = Model(pose.inputs[0], pose.get_layer("img_pose").output)
    imu_update = pose.get_layer("imu_lstm1")
    final_pose = pose.get_layer("pose")
    extent = np.linspace(-.5, .5, rows) * readout
    clips = selection["clips"][:args.limit]
    dest = HERE / "mo-output"
    dest.mkdir(exist_ok=True)
    checked = False
    for number, row in enumerate(clips, 1):
        with np.load(HERE / "samples" / row["clip"], allow_pickle=False) as data:
            reference = data["rolling_only"][:, 2]
            batch = np.stack([cv2.resize(image[..., ::-1], (cols, rows), interpolation=cv2.INTER_LINEAR)
                              for image in reference]).astype("f4") / 255
            estimate = depth(batch, training=False)
            image_features = image_pose(batch, training=False)
            output = {}
            for case in selection["cases"]:
                sensor = np.stack([imu_at(data, case, ready, center + extent, 6)
                                   for center, ready in zip(data["reference_s"], data["rolling_only_ready"], strict=True)])
                sensor = sensor.astype("f4")
                fused = tf.concat((image_features, sensor), axis=-1)
                rolling = final_pose(imu_update(fused, training=False), training=False).numpy()
                if not checked:
                    native = pose([batch, sensor], training=False)["pose"].numpy()
                    np.testing.assert_allclose(native, rolling, atol=1e-6, rtol=1e-5)
                    checked = True
                scan = tf.gather(recenter(rolling / 10), params["lut"], axis=1)
                flow = getFlow(estimate, scan, params).numpy()
                if not np.isfinite(flow).all():
                    raise ValueError(f"Nonfinite published model output for {row['clip']}")
                output[f"mo_{case}"] = np.stack([rectify(img, vector) for img, vector in zip(reference, flow, strict=True)])
            np.savez(dest / row["clip"], **output)
        if number % 48 == 0 or number == len(clips):
            print(f"Mo generated {number}/{len(clips)} clips", flush=True)


if __name__ == "__main__":
    main()
