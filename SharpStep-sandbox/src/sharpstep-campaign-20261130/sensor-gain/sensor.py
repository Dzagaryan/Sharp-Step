"""Paired-electron model using the published nominal Gaussian and row noise."""
from pathlib import Path
import json
import numpy as np

from calibrate import calibration

HERE=Path(__file__).resolve().parent
# Tuples use native 14-bit DN per electron, temporal pixel noise in DN and row noise in DN.
PROFILES={800:(.76504,3.5475867,.5723769),1600:(1.53008,6.29925,.988786),
          2000:(1.9126,2.653871,.33124214),12800:(12.24064,14.245901,1.2749791)}
BLACK,WHITE=512,16383


def ideal(iso):
    g,s,r=PROFILES[iso]
    return dict(gain_dn_per_e=g,black_dn=BLACK,white_dn=WHITE,read_e=float(np.hypot(s,r)/g),
                electrons_to_white=float((WHITE-BLACK)/g))


def record(electrons,read,row,iso,offset=0):
    g,s,r=PROFILES[iso]
    return np.rint(BLACK+offset+g*electrons+s*read+r*row).clip(0,WHITE).astype("u2")


def bench(iso,seed):
    rng=np.random.default_rng(seed)
    y,x=np.indices((216,384))
    sensitivity=(1+.12*(x/383-.5)+.07*(y/215-.5))*np.exp(rng.normal(0,.015,x.shape))
    offset=rng.normal(0,2,x.shape)
    levels=[0,.06,.18,.35]
    pairs=[]
    for level in levels:
        captures=[]
        for _ in range(2):
            mu=level*ideal(iso)["electrons_to_white"]*sensitivity*(1+rng.uniform(-.002,.002))
            shots=rng.poisson(mu)
            captures.append(record(shots,rng.normal(size=x.shape),rng.normal(size=(216,1)),iso,offset))
        pairs.append(captures)
    return np.array(pairs)


def commission():
    diagnostics={}
    for iso in PROFILES:
        rows=[]
        for repeat in range(32):
            pair=bench(iso,[20261201,iso,repeat])
            profile=calibration(pair[0],pair[1:],WHITE)
            if repeat==0:
                np.savez_compressed(HERE/f"bench-{iso}.npz",dark=pair[0],flats=pair[1:],white=WHITE)
            rows.append(profile)
        diagnostics[iso]={"truth":ideal(iso),"measured":rows[0],"replicates":rows}
    (HERE/"calibrations.json").write_text(json.dumps(diagnostics,indent=1)+"\n")


if __name__=="__main__":
    commission()
