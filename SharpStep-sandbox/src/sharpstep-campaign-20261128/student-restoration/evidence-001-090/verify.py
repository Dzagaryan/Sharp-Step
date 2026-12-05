"""Check integrity and input alignment after every primary and secondary row exists."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PRIMARY = STUDY.parent / "compact-confirm"
SECONDARY = STUDY / "loss-study/independent-90"
PRIMARY_METHODS = {"candidate", "rgb", "deepgyro", "first_blind", "photon"}
SECONDARY_METHODS = {"inverse_weighted"}
METRICS = {"psnr", "crop8", "ssim", "mse", "sse", "n", "rgb_sha256"}
KEYS = [f"{k:03}" for k in range(1, 91)]


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_digest(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_rgb(path, rows, methods):
    with np.load(path, allow_pickle=False) as images:
        assert set(images.files) == methods | {"frame_id"}
        np.testing.assert_array_equal(images["frame_id"], [row["frame"] for row in rows])
        for name in sorted(methods):
            pixels = images[name]
            assert pixels.shape == (len(rows), 216, 384, 3) and pixels.dtype == np.uint8
            for im, row in zip(pixels, rows):
                assert set(row["methods"]) == methods
                m = row["methods"][name]
                assert set(m) == METRICS and m["n"] == im.size
                assert m["rgb_sha256"] == image_digest(im)


def main():
    for key in KEYS:
        if not all(path.exists() for path in [PRIMARY / f"scores/{key}.json", SECONDARY / f"rows/{key}.json"]):
            raise SystemExit("At least one assigned result is unpublished; no results opened.")
    manifest = {}
    frame_count = 0
    for key in KEYS:
        primary = PRIMARY / f"scores/{key}.json"
        secondary = SECONDARY / f"rows/{key}.json"
        a, b = read(primary), read(secondary)
        paths = [primary, secondary]
        assert [r["frame"] for r in a] == [r["frame"] for r in b]
        outcome = read(PRIMARY / f"outcomes/{key}.json")
        if outcome["status"] == "zero_observations":
            assert not a and not b and outcome["eligible_frames"] in (0, [])
        else:
            exposure = PRIMARY / f"frames/{key}.npz"
            native = PRIMARY / f"motion/{key}.npz"
            i1 = PRIMARY / f"scores/rgb/{key}.npz"
            i2 = SECONDARY / f"rgb/{key}.npz"
            paths.extend([exposure, native, i1, i2])
            with np.load(exposure, allow_pickle=False) as src:
                noisy, sharp = src["noisy"], src["sharp"]
                np.testing.assert_array_equal(src["frame_id"], [r["frame"] for r in a])
                for row, other, x, y in zip(a, b, noisy, sharp):
                    assert row["noisy_sha256"] == other["source_noisy_sha"] == image_digest(x)
                    assert row["sharp_sha256"] == other["source_sharp_sha"] == image_digest(y)
                    assert row["input_field_sha256"] == other["guide_sha"]
                    assert row["last_gyro_time_s"] <= row["close_s"] + 1e-10
            check_rgb(i1, a, PRIMARY_METHODS)
            check_rgb(i2, b, SECONDARY_METHODS)
        paths.append(PRIMARY / f"outcomes/{key}.json")
        manifest.update({str(p.relative_to(STUDY.parent)): file_digest(p) for p in paths})
        frame_count += len(a)
    path = HERE / "artifacts.sha256"
    path.write_text("".join(f"{v}  {k}\n" for k,v in sorted(manifest.items())))
    audit = dict(assignments=len(KEYS), paired_frames=frame_count, primary_methods=sorted(PRIMARY_METHODS),
                 secondary_methods=sorted(SECONDARY_METHODS), complete_full_rgb_checks=True,
                 input_guide_and_reference_checks=True, metric_contrasts_calculated=False,
                 artifact_manifest_sha256=file_digest(path), checked_files=len(manifest))
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
