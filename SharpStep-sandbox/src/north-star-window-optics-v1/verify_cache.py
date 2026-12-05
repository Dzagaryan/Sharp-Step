"""Check on-disk images, timestamps, poses and previous full-frame photometry using the old GS8 controls."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"control_gs"))
from photon_restore import filter_rgb


def main():
    cv2.setNumThreads(1)
    result=[]
    for p in sorted((ROOT/"cases").glob("*.npz")):
        past=json.loads((ROOT.parent/"north-star-preview-psf-v1"/"scores"/(p.stem+".json")).read_text())
        older=past["quality"]["scores"]
        errors=[]
        with np.load(p) as data:
            assert np.array_equal(data["frame_id"],np.arange(30,48))
            np.testing.assert_array_equal(data["center_s"],(data["frame_id"]+.5)/30)
            for ms in (2,8):
                key=str(ms)
                raw=data["raw"+key]
                photon=data["photon"+key]
                hashes=data["raw_sha"+key]
                assert raw.shape==photon.shape==(18,216,384,3) and raw.dtype==photon.dtype==np.uint8
                times=data["sub_s"+key]
                np.testing.assert_allclose(times.mean(axis=1),data["center_s"],rtol=0,atol=1e-14)
                np.testing.assert_allclose(np.diff(times,axis=1),ms/24000,rtol=0,atol=1e-15)
                np.testing.assert_allclose(data['sub_weights'],1/24,rtol=0,atol=0)
                for i,frame in enumerate(raw):
                    assert hashlib.sha256(frame).hexdigest()==hashes[i]
                    assert np.array_equal(filter_rgb(frame,1000,ms),photon[i])
                assert data["sub_sha"+key].shape==(18,24)
                assert np.max(np.abs(np.linalg.det(data["sub_rotation"+key])-1))<1e-12
                assert np.isfinite(data["sub_position"+key]).all()
                if ms==8:
                    for method, images in (("raw",raw),("filter",photon)):
                        diff=images[6:].astype("f4")-data["sharp"][6:]
                        for label,area in (("full_db",diff),("crop_db",diff[:,8:-8,8:-8])):
                            db=np.mean(10*np.log10(255**2/np.mean(area**2,axis=(1,2,3),dtype=np.float64)))
                            errors.append(float(abs(db-older[method][label])))
            assert max(errors)<1e-11
        result.append({"case":p.stem,"gs8_previous_full_and_crop_max_difference_db":max(errors)})
    assert len(result)==36
    (ROOT/"cache-qa.json").write_text(json.dumps({"cases":result,"verified_filter_rgb_images":1296,
        "previous_GS8_photometry_comparisons":144,"largest_previous_photometry_error_db":max(v["gs8_previous_full_and_crop_max_difference_db"] for v in result)},indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
