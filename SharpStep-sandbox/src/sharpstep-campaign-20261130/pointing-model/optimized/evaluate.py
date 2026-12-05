from pathlib import Path
import argparse
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("frozen_comparisons",HERE.parent/"evaluate.py")
parent=importlib.util.module_from_spec(s)
s.loader.exec_module(parent)
parent.HERE=HERE
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--one",nargs=2)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.smoke:
        row=parent.prior.read(HERE.parents[1]/"closed-loop-pointing/design.json")["clips"][0]
        parent.individual(HERE/"smoke",row,"learn_gyro")
    else:
        rows=parent.prior.read(HERE/"design.json")["clips"]
        if args.one:
            key,arm=args.one
            parent.individual(HERE/"runs"/key/arm,next(r for r in rows if r["clip_id"]==key),arm)
        else:
            assert len(rows)==72
            parent.dump(HERE/"results.json",{k:parent.summary([r for r in rows if r["split"]==k]) for k in ("nominal","transfer")})
