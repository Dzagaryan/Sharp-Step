"""List physically recorded image and reference streams, plus the overlap with prior experiments."""
import json
import sqlite3
import tarfile

from sensors import HERE, CACHE, PROJ, SPEC, zarr_array


def main():
    forecast = json.loads((PROJ/"runs/sharpstep-campaign-20261128/physical-forecast-missions/frozen.json").read_text())
    archive = {}
    for folder in sorted(f for f in CACHE.iterdir() if f.is_dir()):
        record = dict(local_tar_names=sorted(x.name for x in folder.glob("*.tar")), jpeg_frames=0)
        if (folder/"hdr_front.tar").is_file():
            with tarfile.open(folder/"hdr_front.tar") as data:
                record["camera_zarr_arrays"] = [s.split("/")[1] for s in data.getnames() if s.endswith("/.zarray")]
                record["camera_timestamps"] = len(zarr_array(data, "hdr_front/timestamp"))
                a = json.load(data.extractfile("hdr_front/.zattrs"))
                record["calibration"] = {k:a["camera_info"][k] for k in ("width","height","distortion_model")}
        if (folder/"hdr_frames.tar").is_file():
            with tarfile.open(folder/"hdr_frames.tar") as data:
                ids = sorted(int(s.split("/")[-1].split(".")[0]) for s in data.getnames() if s.endswith(".jpeg"))
            record.update(jpeg_frames=len(ids),first_id=ids[0],last_id=ids[-1],contiguous=ids == list(range(ids[0],ids[-1]+1)))
        record["old_tracking_split"] = next((mode for mode in ("train","holdout") if folder.name in SPEC[mode]),None)
        record["old_forecast_split"] = next((mode for mode in ("train","validation","holdout") if folder.name in forecast[mode]),None)
        archive[folder.name] = record
    jeplo = {}
    for path in sorted((PROJ/"cache/jeplo").glob("*/rosbag.db3")):
        con = sqlite3.connect(f"file:{path}?mode=ro",uri=True)
        jeplo[path.parent.name] = [dict(name=n, kind=t) for n,t in con.execute("select name,type from topics")]
        con.close()
    octo = {}
    for name,part in (("short","calibration"),("long","holdout")):
        folder = PROJ/"cache/octosense"
        source = json.loads((folder/(part+"-channels")/"provenance.json").read_text())
        octo[name] = dict(left=(folder/name/"img_left.mp4").stat().st_size,right=(folder/name/"img_right.mp4").stat().st_size,
                          sensors=source["sensors"], source=source["source"],
                          previous_pose=True,previous_pose_rescue=True,exposure=source["exposure_or_gain_fields"])
    out = dict(grandtour=archive,jeplo=jeplo,octosense=octo,
               total_grandtour_JPEG=sum(v["jpeg_frames"] for v in archive.values()),
               source_scope="Physical dataset caches of SharpStep. Posed simulated videos, demo archives, SDK models and Dojo simulation evaluation runs do not constitute independent physical missions.")
    (HERE/"inventory.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

