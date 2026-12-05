"""Independent warm-free repeats of one predeclared complete rollout per initial state."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from exposure import HERE,solve

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evidence",type=Path,default=HERE/"triplicate-reproduction.json")
    args=parser.parse_args()
    files={}
    with tempfile.TemporaryDirectory(prefix="sharpstep-confirm-GS20.") as tmp:
        check=Path(tmp)/"scores"
        for label in ("dense-01-A","dense-02-B","dense-03-Z"):
            solve(label,check)
            expected=(HERE/"scores"/(label+".json")).read_bytes()
            actual=(check/(label+".json")).read_bytes()
            assert expected==actual
            files[label]=hashlib.sha256(actual).hexdigest()
    args.evidence.write_text(json.dumps(dict(repeated_frames=432,repeated_exposures=864,repeated_windows=36,byte_exact=files),indent=1)+"\n")
