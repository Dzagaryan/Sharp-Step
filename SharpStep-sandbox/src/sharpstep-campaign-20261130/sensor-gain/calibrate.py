"""Calibrate a linear ADC at one fixed exposure/gain from dark and flat-field pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def calibration(dark, flats, white):
    dark, flats = np.asarray(dark), np.asarray(flats)
    if dark.ndim!=3 or dark.shape[0]!=2 or flats.ndim!=4 or flats.shape[1:]!=dark.shape or len(flats)<2:
        raise ValueError("Expected dark[2,H,W] and at least two flat pairs [L,2,H,W]")
    if dark.dtype!=np.uint16 or flats.dtype!=np.uint16 or min(dark.shape[1:])<16 or not 1<=white<=65535:
        raise ValueError("Expected native unpacked uint16 codes and known white level")
    if dark.max()>white or flats.max()>white:
        raise ValueError("Native code outside declared range")
    if any(np.array_equal(a,b) for a,b in (dark,*flats)):
        raise ValueError("Repeated exposure bytes cannot estimate temporal variance")
    def stats(x):
        a,b = x.astype("f8")
        v = [np.var(a[y::2,z::2]-b[y::2,z::2],ddof=1)/2 for y in range(2) for z in range(2)]
        return float((a.mean()+b.mean())/2),float(np.mean(v))
    black, read_variance = stats(dark)
    if np.mean(dark==0)>.002 or read_variance<=1/12:
        raise ValueError("Dark distribution is clipped or unresolved")
    observed = [stats(f) for f in flats if np.mean((f==white)|(f==0))<.001]
    if len(observed)<2:
        raise ValueError("Insufficient unsaturated calibration levels")
    x,v=np.array(observed).T
    x=x-black
    if np.min(x)<=0 or np.ptp(x)<.025*(white-black):
        raise ValueError("Flat illumination levels have insufficient spread")
    # Constrain the intercept with the independent temporal dark measurement.
    gain = float(x@(v-read_variance)/(x@x))
    if gain<=0 or np.any(v<=read_variance):
        raise ValueError("Flat fields disagree with a positive shot-noise slope")
    sigma_dn = np.sqrt(read_variance-1/12)
    return dict(black_dn=black,white_dn=int(white),gain_dn_per_e=gain,read_e=float(sigma_dn/gain),
                electrons_to_white=float((white-black)/gain),levels_used=len(x),
                relative_fit_residual=float(np.linalg.norm(v-read_variance-gain*x)/np.linalg.norm(gain*x)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs",type=Path,help="NPZ with dark[2,H,W], flats[L,2,H,W] and white")
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    with np.load(args.pairs,allow_pickle=False) as data:
        profile=calibration(data["dark"],data["flats"],int(data["white"].item()))
    profile["input_sha256"]=hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(profile,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
