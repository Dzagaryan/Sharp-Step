"""Run a fixed camera and action loop across real sensor packet rates and transport delays."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent

def run(row):
    root,clip,mode,rate,delay=row
    output=root/clip/f"{mode}-{rate}-{delay}"
    if (output/"vision/controller.json").is_file():
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    cmd=["bash",str(HERE/"run_single_sim.sh"),str(HERE/"run_visual_servo.py"),"--design",str(root/"design.json"),
         "--output",str(output),"--clip",clip,"--mode",mode,"--imu-hz",str(rate),"--imu-delay-ms",str(delay)]
    with output.with_suffix(".log").open("w") as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("root",type=Path);p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    root=args.root.resolve();d=json.loads((root/"design.json").read_text())
    jobs=[]
    for route in d["clips"]:
        clip=route["clip_id"]
        jobs.extend((root,clip,mode,h,ms) for h in d["rates_hz"] for ms in d["transport_ms"] for mode in d["modalities"])
        jobs.extend((root,clip,mode,10,20) for mode in d["controls"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,jobs))
