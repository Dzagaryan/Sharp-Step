"""Regenerate the physical inputs and verify every electron and sealed RGB on one CPU."""
import argparse
import json
from pathlib import Path
from bench import HERE, PreparedTileNoise, make_frames, synthetic_check, verify_photons


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--result", type=Path, default=HERE/"results.json")
    args=p.parse_args()
    reference=json.loads(args.result.read_text())
    inputs, sources=make_frames()
    manifests={p:h for h,p in (line.split("  ",1) for line in (HERE/"inputs.sha256").read_text().splitlines())}
    assert sources == manifests
    assert synthetic_check() == reference["synthetic_checks"]
    noise={}
    checks=[]
    try:
        for f in inputs:
            key=f["seed"]
            if key not in noise:
                noise[key]=PreparedTileNoise(key,1000,"serial",pin=False)
            checks.append(verify_photons(f,noise[key]))
    finally:
        for n in noise.values(): n.close()
    assert checks == reference["checks"]
    print("Validated every registered input, intermediate integer count, final encoded frame, and corner case.")


if __name__=="__main__":
    main()
