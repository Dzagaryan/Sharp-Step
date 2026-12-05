from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from edge import EdgeSignal
from shared import ROOT, OFF, LampWorld, acquire, filter_rgb, write


def train_scene(j):
    seed = 8922317 + 977 * j
    rng = np.random.default_rng(seed)
    direction = -1 if j % 2 else 1
    x = rng.uniform(-2.0, -0.7)
    y = rng.uniform(-0.24, 0.24)
    z = rng.uniform(0.34, 0.52)
    pitch = rng.uniform(-0.048, 0.048)
    roll = rng.uniform(-0.045, 0.045)
    start = rng.uniform(0.02, 0.16)
    velocity = rng.uniform(0.55, 1.15)
    forward = rng.uniform(0.06, 0.43)
    phase = rng.uniform(0, 2 * np.pi)
    target_heading = np.arctan2(-0.4 - y, 3.06 - x)
    event = (rng.integers(15, 25) + 0.5) / 30 + rng.uniform(-0.009, 0.009)

    def poses(t):
        xyz = np.column_stack(
            (
                x + forward * t,
                y + 0.025 * np.sin(3 * t + phase),
                z + 0.011 * np.sin(13 * t + phase),
            )
        )
        yaw = (
            target_heading
            + direction * (start + velocity * t)
            + 0.018 * np.sin(8 * t + phase)
        )
        r = Rotation.from_euler(
            "ZYX",
            np.column_stack(
                (
                    yaw,
                    pitch + 0.02 * np.sin(11 * t + phase),
                    roll + 0.025 * np.cos(6 * t + phase),
                )
            ),
        ).as_matrix()
        return xyz, r

    worlds = {v: LampWorld(seed, v, event) for v in ("go", "stop")}
    observations = {}
    for ms in (2, 8):
        ds = {(m, im): EdgeSignal(np.inf) for m in worlds for im in ("raw", "photon")}
        for i in range(32):
            t = (i + 0.5) / 30 + OFF * ms / 1000
            xyz, r = poses(t)
            green = acquire(worlds["go"], seed, i, ms, t, xyz, r)
            for material, world in worlds.items():
                img = (
                    green
                    if material == "go" or max(t) < event
                    else acquire(world, seed, i, ms, t, xyz, r)
                )
                for field, rgb in [("raw", img), ("photon", filter_rgb(img, 1000, ms))]:
                    obs = ds[material, field](rgb)
                    key = "/".join((str(ms), field, material))
                    observations.setdefault(key, []).append(
                        dict(
                            frame=i,
                            really_red=bool(material == "stop" and max(t) >= event),
                            base=obs["base"],
                            score=obs["score"],
                        )
                    )
    return dict(index=j, seed=seed, event_s=event, observations=observations)


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "registered.sha256"], cwd=ROOT, check=True
    )
    with ProcessPoolExecutor(max_workers=2) as p:
        rows = list(p.map(train_scene, range(32)))
    maxgo = max(
        q["score"]
        for r in rows
        for k, z in r["observations"].items()
        if k.endswith("/go")
        for q in z
    )
    threshold = (
        float(np.nextafter(1.1 * max(3.0, maxgo), np.inf))
        if maxgo >= 3.0
        else float(np.nextafter(3.0, np.inf))
    )
    negative = [
        z for r in rows for k, z in r["observations"].items() if k.endswith("/go")
    ]
    positive = [
        z for r in rows for k, z in r["observations"].items() if k.endswith("/stop")
    ]
    write(ROOT / "training.json", rows)
    write(
        ROOT / "threshold.json",
        dict(
            threshold=threshold,
            maximum_training_go=maxgo,
            seeds=32,
            training_go_sequences=len(negative),
            training_positive_sequences=len(positive),
            go_frames=sum(map(len, negative)),
            go_false=sum(
                any(q["base"] == "stop" or q["score"] > threshold for q in z)
                for z in negative
            ),
            positive_any=sum(
                any(
                    q["really_red"] and (q["base"] == "stop" or q["score"] > threshold)
                    for q in z
                )
                for z in positive
            ),
            positive_fallback=sum(
                any(q["really_red"] and q["score"] > threshold for q in z)
                for z in positive
            ),
        ),
    )
    print("training complete", threshold, flush=True)


if __name__ == "__main__":
    main()
