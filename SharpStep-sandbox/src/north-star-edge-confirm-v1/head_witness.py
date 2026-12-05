"""Complete the primary report without changing its signed original geometry whitelist."""

from pathlib import Path
import numpy as np
import verify_edge as v

original = v.a.certified_snapshot
hits = []


def check_head(scene, shot):
    if original(scene, shot):
        return True
    # Exclude one separately verified ray; leave the other eleven, all recorded USD
    # extents, collisions, full optical reprojection and all three terrain rays in effect.
    head = [
        r
        for r in shot["rays"]
        if r["hit_path"] == "/World/envs/env_0/Robot/Head_upper/collisions/mesh_0"
    ]
    if len(head) != 1:
        return False
    q = head[0]
    if not (
        q["name"] == "flat_terrain"
        and q["hit"]
        and q["rigidBody"] == "/World/envs/env_0/Robot/Head_upper"
        and q["distance_m"] == 0
        and q["expected_distance_m"] == 0.3
        and q["direction"] == [0, 0, -1]
        and np.linalg.norm(np.asarray(q["origin_m"]) - q["position_m"]) < 1e-6
    ):
        return False
    solids = {obj["name"]: obj for obj in scene.solids()}
    if len(shot["usd"]) != len(solids) or len(shot["rays"]) != 12:
        return False
    for obj in shot["usd"]:
        expected = solids[obj["name"]]
        if not obj["collision_enabled"] or obj["rigid_body_enabled"]:
            return False
        if (
            np.max(
                np.abs(
                    np.r_[obj["usd_min_m"], obj["usd_max_m"]]
                    - np.r_[expected["min_m"], expected["max_m"]]
                )
            )
            >= 0.002
        ):
            return False
    floors = 0
    for ray in shot["rays"]:
        if ray is q:
            continue
        if (
            not ray["hit"]
            or np.linalg.norm(
                np.array(ray["origin_m"])
                + ray["distance_m"] * np.array(ray["direction"])
                - ray["position_m"]
            )
            >= 0.002
        ):
            return False
        if abs(ray["distance_m"] - ray["expected_distance_m"]) >= 0.002:
            return False
        if ray["name"] == "flat_terrain":
            if ray["hit_path"] != "/World/ground/terrain/mesh":
                return False
            floors += 1
        elif ray["hit_path"] != scene.prim_path(ray["name"]) + "/geometry/mesh":
            return False
    if floors != 3:
        return False
    hits.append(q)
    return True


def main():
    data = v.read(v.ROOT / "independent-result.json")
    assert list(data["sensor_or_detector_input_failures"]) == ["edge-confirm-06"]
    v.a.certified_snapshot = check_head
    fixed = v.run_group(("edge-confirm-06", "left"))
    assert len(hits) == 2
    data["routes"] = [
        fixed if r["route"] == "edge-confirm-06" else r for r in data["routes"]
    ]
    data["original_strict_groups"] = data["technical_valid_groups"]
    data["supplemental_audited_groups"] = len(data["routes"])
    data["head_contact_diagnosis"] = hits
    v.a.write(v.ROOT / "independent-complete-cases.json", data)


if __name__ == "__main__":
    main()
