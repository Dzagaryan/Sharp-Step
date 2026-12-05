"""Probe the named public read endpoints, observable local codecs and installed capture devices."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,shutil,subprocess,tarfile,urllib.request
import h5py
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
urls={
    "SID original Sony archive":"https://storage.googleapis.com/isl-datasets/SID/Sony2025.zip",
    "CRVD authors folder":"https://drive.google.com/drive/folders/1TZhNrsJ4tmKaU7b9b_9hkJIhwMi9Tfk3",
    "AIM video organizers":"https://www.codabench.org/competitions/8729/",
    "SIDD original source":"https://abdokamel.github.io/sidd/index.html",
    "Oxford official access":"https://robotcar-dataset.robots.ox.ac.uk/downloads/",
    "St Lucia authors":"https://asrl.utias.utoronto.ca/~mdw/uqstluciadataset.html",
    "Hugging Face public dataset host":"https://huggingface.co/datasets",
    "GitHub author metadata":"https://raw.githubusercontent.com/cao-cong/RViDeNet/master/README.md"
}
def probe(item):
    name,url=item
    try:
        # HEAD does not pull any large data into the workspace.
        with urllib.request.urlopen(urllib.request.Request(url,method="HEAD"),timeout=7) as f:
            out=dict(status=f.status,mime=f.headers.get("Content-Type"),length=f.headers.get("Content-Length"))
    except OSError as exc:
        out={"error":str(exc)}
    return name,dict(url=url,**out)
with ThreadPoolExecutor(max_workers=4) as pool:
    endpoints=dict(pool.map(probe,urls.items()))
out=dict(endpoints=endpoints,local_hardware={x:sorted(map(str,Path('/').glob(x))) for x in
         ["dev/video*","dev/media*","dev/bus/usb/*","sys/class/video4linux/*"]},v4l2_ctl=shutil.which("v4l2-ctl"),ffprobe={})
for ride in ("short","long"):
    p=PROJECT/'cache/octosense'/ride/'img_left.mp4'
    cmd=["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=codec_name,pix_fmt,width,height,avg_frame_rate","-of","json",str(p)]
    out["ffprobe"][ride]=json.loads(subprocess.check_output(cmd))["streams"]
with h5py.File(PROJECT/"cache/octosense/short/data.h5") as h:
    paths=[];h.visit(paths.append)
    out["octosense_short_groups"]=list(h)
    out["photometric_or_raw_names"]=[n for n in paths if any(k in n.lower() for k in ("gain","exposure","bayer","raw"))]
with tarfile.open(PROJECT/'cache/grandtour-exposure/2024-11-25-16-36-19/hdr_front.tar') as f:
    out["grandtour_per_frame_arrays"]=[n for n in f.getnames() if n.endswith("/.zarray")]
out["raw_extension_candidates"]=(HERE/'local-raw-paths.txt').read_text().splitlines()
out["tiff_candidates"]=(HERE/'local-tiff-paths.txt').read_text().splitlines()
(HERE/"access.json").write_text(json.dumps(out,indent=2)+'\n')
