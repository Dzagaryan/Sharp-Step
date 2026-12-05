"""Read the pinned GrandTour calibration and holdout channels without extracting archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tarfile
from urllib.request import urlopen

from numcodecs import get_codec
import numpy as np


PROTOCOL = Path(__file__).with_name("grandtour_exposure_protocol.json")
DATASET = "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve"
FEET = ("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT")
CHANNELS = {
    "hdr_front": ("timestamp", "sequence_id"),
    "stim320_imu": ("timestamp", "ang_vel"),
    "anymal_imu": ("timestamp", "ang_vel", "lin_acc"),
    "anymal_command_twist": ("timestamp", "linear", "angular"),
    "anymal_state_state_estimator": ("timestamp", "joint_positions", "joint_velocities",
                                     *(f"{foot}_{field}" for field in ("contact", "wrench_force") for foot in FEET)),
}
FIRST_FRAME = 100
LAST_FRAME = 700


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def zarr_array(archive: tarfile.TarFile, key: str) -> np.ndarray:
    with archive.extractfile(f"{key}/.zarray") as stream:
        info = json.load(stream)
    shape, chunks = tuple(info["shape"]), tuple(info["chunks"])
    if (info["zarr_format"] != 2 or info["filters"] is not None or info["order"] != "C" or not shape
            or len(shape) != len(chunks) or any(size > chunk for size, chunk in zip(shape[1:], chunks[1:]))):
        raise ValueError(f"Unsupported Zarr layout for {key}")
    codec = get_codec(info["compressor"])
    blocks = []
    for start in range(0, shape[0], chunks[0]):
        chunk_index = ".".join([str(start // chunks[0])] + ["0"] * (len(shape) - 1))
        with archive.extractfile(f"{key}/{chunk_index}") as stream:
            block = np.frombuffer(codec.decode(stream.read()), dtype=info["dtype"]).reshape(chunks)
        rows = min(shape[0] - start, chunks[0])
        blocks.append(block[:rows][(slice(None), *(slice(n) for n in shape[1:]))].copy())
    return np.concatenate(blocks)


def channels(folder: Path) -> dict:
    output = {}
    for group, fields in CHANNELS.items():
        with tarfile.open(folder / f"{group}.tar", "r") as archive:
            values = {name: zarr_array(archive, f"{group}/{name}") for name in fields}
        time = values["timestamp"]
        if (time.ndim != 1 or len(time) < 2 or not np.all(np.diff(time) > 0)
                or any(len(value) != len(time) or not np.isfinite(value).all() for value in values.values())):
            raise ValueError(f"Invalid telemetry in {folder.name}/{group}")
        output[group] = values
    return output


def image_prefix(url: str, path: Path) -> None:
    """Save the prespecified contiguous set of supplied JPEG members."""
    tmp = path.with_suffix(".partial")
    with urlopen(url, timeout=50) as response, tarfile.open(fileobj=response, mode="r|") as source, \
            tarfile.open(tmp, "w") as output:
        index = 0
        for member in source:
            if member.isdir():
                continue
            if not member.isfile() or member.name != f"hdr_front/{index:06d}.jpeg":
                raise ValueError(f"Unexpected image member {member.name!r}, expected frame {index}")
            if index >= FIRST_FRAME:
                with source.extractfile(member) as stream:
                    output.addfile(member, stream)
            if index == LAST_FRAME:
                break
            index += 1
        else:
            raise ValueError(f"Missing prespecified images in {url}")
    tmp.replace(path)


def fetch(cache: Path, split: str, include_channels: bool) -> None:
    spec = protocol()
    base = f"{DATASET}/{spec['data_revision']}"

    def download(job: tuple[str, str]) -> None:
        mission, group = job
        folder = cache / mission
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"{group}.tar"
        if output.exists():
            return
        if group == "hdr_frames":
            image_prefix(f"{base}/{mission}/images/hdr_front.tar", output)
        else:
            tmp = output.with_suffix(".partial")
            subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "160", "-o", str(tmp),
                            f"{base}/{mission}/data/{group}.tar"], check=True)
            tmp.replace(output)
        print(f"{mission}/{group}: {output.stat().st_size} bytes", flush=True)

    groups = (*CHANNELS, "hdr_frames") if include_channels else ("hdr_frames",)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, ((mission, group) for group in groups for mission in spec[split])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("split", choices=("train", "holdout"))
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    fetch(args.cache, args.split, not args.images_only)
