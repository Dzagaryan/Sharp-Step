"""Check whether GrandTour's fixed-exposure HDR stream offers capture-time choices."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from numcodecs import get_codec
import numpy as np


def timestamps(archive: tarfile.TarFile) -> np.ndarray:
    prefix = "hdr_front/timestamp"
    with archive.extractfile(f"{prefix}/.zarray") as stream:
        meta = json.load(stream)
    (length,) = meta["shape"]
    (chunk_size,) = meta["chunks"]
    if meta["zarr_format"] != 2 or meta["filters"] is not None or np.dtype(meta["dtype"]).kind != "f":
        raise ValueError("Expected a one-dimensional, unfiltered floating-point Zarr v2 timestamp array")
    codec = get_codec(meta["compressor"])
    chunks = []
    for start in range(0, length, chunk_size):
        with archive.extractfile(f"{prefix}/{start // chunk_size}") as stream:
            chunk = np.frombuffer(codec.decode(stream.read()), dtype=meta["dtype"])
        count = min(length - start, chunk_size)
        if len(chunk) < count:
            raise ValueError("Incomplete timestamp chunk")
        chunks.append(chunk[:count])
    seconds = np.concatenate(chunks)
    if len(seconds) < 3 or not np.isfinite(seconds).all() or not (np.diff(seconds) > 0).all():
        raise ValueError("Expected at least three strictly increasing capture timestamps")
    return seconds - seconds[0]


def summarize(seconds: np.ndarray, low: int, high: int) -> dict:
    milliseconds = 1000 * seconds
    gaps = np.diff(milliseconds)
    first = np.searchsorted(milliseconds, milliseconds[:-1] + low, side="left")
    last = np.searchsorted(milliseconds, milliseconds[:-1] + high, side="right")
    options = last - first
    return {
        "gap_limits_ms": [low, high],
        "no_legal_next_frame": int((options == 0).sum()),
        "exactly_one_legal_next_frame": int((options == 1).sum()),
        "multiple_legal_next_frames": int((options > 1).sum()),
        "legal_jumps_that_skip_a_frame": int(np.maximum(last - np.maximum(first, np.arange(len(gaps)) + 2), 0).sum()),
    }


def inspect(path: Path) -> dict:
    with tarfile.open(path, mode="r") as archive:
        seconds = timestamps(archive)
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "archive": path.name,
        "archive_sha256": checksum,
        "frames": len(seconds),
        "consecutive_gap_min_median_max_ms": np.quantile(1000 * np.diff(seconds), [0, .5, 1]).tolist(),
        "force_benchmark": summarize(seconds, 90, 110),
        "physical_pilot": summarize(seconds, 80, 120),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({"stream": "hdr_front", "missions": [inspect(path) for path in args.archives]}, indent=2))
