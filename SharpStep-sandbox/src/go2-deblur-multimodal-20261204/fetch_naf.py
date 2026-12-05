"""Stage published NAFNet GoPro width64 weights and the matching author source."""
import hashlib
import json
from pathlib import Path
import re
import requests

ROOT = Path(__file__).resolve().parent / "author" / "nafnet"
REPO = "megvii-research/NAFNet"
GOOGLE = "1S0PVRbyTakYY9a82kujgZLbMihfNBLfC"
def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = "SharpStep-Research/1"
    metadata = ROOT / "source.json"
    rev = "2b4af71ebe098a92a75910c233a3965a3e93ede4"
    expected = "329d3ab40"+"77b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f"
    files = ["basicsr/models/archs/NAFNet_arch.py", "basicsr/models/archs/arch_util.py",
             "basicsr/models/archs/local_arch.py", "options/test/GoPro/NAFNet-width64.yml", "LICENSE"]
    for name in files:
        dest = ROOT / Path(name).name
        if not dest.exists():
            response = s.get(f"https://raw.githubusercontent.com/{REPO}/{rev}/{name}", timeout=40)
            response.raise_for_status()
            dest.write_bytes(response.content)
    metadata.write_text(json.dumps({"repository":REPO,"revision":rev,"files":files,"drive_id":GOOGLE}, indent=2))
    dest = ROOT / "NAFNet-GoPro-width64.pth"
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:raise ValueError("NAFNet checkpoint digest mismatch")
        return
    url = "https://drive.usercontent.google.com/download"
    query = dict(id=GOOGLE,export="download",confirm="t")
    response = s.get(url, params=query, stream=True, timeout=90)
    response.raise_for_status()
    if "text/html" in response.headers.get("Content-Type",""):
        page = response.text
        fields = dict(re.findall(r'<input[^>]* name="([^"]+)"[^>]* value="([^"]*)"',page))
        if not fields:
            raise RuntimeError(page[:300])
        response = s.get(url,params={**query,**fields},stream=True,timeout=90)
        response.raise_for_status()
    part = dest.with_suffix(".partial")
    dig = hashlib.sha256()
    with part.open("wb") as stream:
        for chunk in response.iter_content(2**20):
            stream.write(chunk)
            dig.update(chunk)
    if part.stat().st_size < 60_000_000:
        raise ValueError(f"short download {part.stat().st_size}")
    if dig.hexdigest()!=expected:raise ValueError("Downloaded NAFNet checkpoint digest mismatch")
    part.replace(dest)
    (ROOT/"weights.sha256").write_text(f"{dig.hexdigest()}  {dest.name}\n")
    print(dest, dest.stat().st_size, dig.hexdigest())
if __name__ == "__main__":
    run()
