"""Read only the streams used from pinned OctoSense Go2-W recordings."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import fsspec
import h5py
import hdf5plugin  # Registers the compression filters used by OctoSense.
import numpy as np

from exposure_novelty import digest


PROTOCOL = Path(__file__).with_name("octosense_replay_protocol.json")
FIELDS = {
    "left_t": "img/left/t", "right_t": "img/right/t",
    "left_intrinsics": "img/left/intrinsics", "right_intrinsics": "img/right/intrinsics",
    "left_dist": "img/left/dist_coeffs", "right_dist": "img/right/dist_coeffs",
    "resolution": "img/left/resolution", "right_to_left": "calib/imgl_T_imgr",
    "imu_t": "vectornav/t", "gyro": "vectornav/ang_vel_raw", "acceleration": "vectornav/accel_raw",
    "low_t": "robot/low_state/t", "q": "robot/low_state/motor_q", "dq": "robot/low_state/motor_dq",
    "forces": "robot/low_state/foot_force", "command_t": "robot/controller/t",
    "lx": "robot/controller/lx", "ly": "robot/controller/ly", "rx": "robot/controller/rx", "ry": "robot/controller/ry",
}


def read_protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def extract(split: str, cache: Path, output: Path) -> None:
    protocol = read_protocol()
    spec = protocol[split]
    url = f"{protocol['source']}/resolve/{protocol['revision']}/unitree/sess1/{spec['sequence']}/data.h5"
    local = cache / "data.h5"
    with ExitStack() as stack:
        if local.exists():
            if digest(local) != spec["data_h5_sha256"]:
                raise ValueError(f"Local telemetry differs from the released file: {local}")
            source = local
        else:
            http = fsspec.filesystem("http", client_kwargs={"trust_env": True})
            source = stack.enter_context(http.open(url, "rb", size=spec["data_h5_bytes"], block_size=262144,
                                                   cache_type="blockcache"))
        data = stack.enter_context(h5py.File(source, "r"))
        arrays = {key: np.asarray(data[name]) for key, name in FIELDS.items()}
        duration_fields = [key for key in data["img/left"] if "exposure" in key.lower() or "gain" in key.lower()]
    for name, value in arrays.items():
        if not np.isfinite(value).all() or (name.endswith("_t") and np.any(np.diff(value) <= 0)):
            raise ValueError(f"Invalid {name} in {split} sequence")
    output.mkdir()
    np.savez_compressed(output / "channels.npz", **arrays)
    provenance = {"source": url, "mode": "local_full_sha256" if local.exists() else "http_ranges_pinned_revision",
                  "released_data_sha256": spec["data_h5_sha256"],
                  "channels_sha256": digest(output / "channels.npz"), "exposure_or_gain_fields": duration_fields,
                  "sensors": {key: {"samples": len(array), "duration_s": float(array[-1] - array[0]),
                                    "median_rate_hz": float(1 / np.median(np.diff(array)))}
                              for key, array in arrays.items() if key.endswith("_t")}}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("calibration", "holdout"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    extract(**vars(parser.parse_args()))
