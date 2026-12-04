"""Run the explicitly registered capture/restoration treatments on independent Go2 routes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

from run_action_clock import ISAAC, STAND


def run(case):
    root, clip, light, capture, restore = case
    output = root / clip / str(light) / f"{capture}-{restore}"
    if (output / "vision/active-camera.json").is_file():
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sharpstep-integrated-") as area:
        env = os.environ | {"OMNI_KIT_ACCEPT_EULA":"YES","PYTHONDONTWRITEBYTECODE":"1",
                            "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"2"}
        for key, name in [("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_STATE_HOME","state"),
                          ("WARP_CACHE_PATH","warp"),("XDG_DATA_HOME","data")]:
            env[key]=str(Path(area)/name)
        with output.with_suffix(".log").open("w") as log:
            cmd=[str(ISAAC),"-B","-u",str(STAND/"control_gs/run_visual_servo.py"),"--design",str(root/"design.json"),
                 "--output",str(output),"--clip",clip,"--mode","raw" if restore=="raw" else "sensor",
                 "--light",str(light),"--capture",capture,"--restoration",restore]
            subprocess.run(cmd,cwd=area,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(f"{clip} {light} {capture}/{restore}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve()
    design=json.loads((root/"design.json").read_text())
    jobs=[(root,r["clip_id"],l,c,p) for r in design["clips"] for l in design["lights"] for c,p in design["arms"]]
    if args.smoke:
        jobs=[(root,design["clips"][0]["clip_id"],design["lights"][0],"fusion","fusion_pre")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,jobs))
