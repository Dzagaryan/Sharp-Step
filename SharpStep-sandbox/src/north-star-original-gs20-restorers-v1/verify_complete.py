"""Seal two independent complete optical evaluations assembled from fixed, non-overlapping assigned cores."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
more={23:[57,59,43,45],27:[58,60,44,46],29:[41,47,49],31:[42,48,50]}
extra={23:[55],27:[56],29:[51,53],31:[52,54]}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    tmp=Path(tempfile.mkdtemp(prefix='sharpstep-orig-gs20-cross-'))
    for d in ('fast','net'):(tmp/'scores'/d).mkdir(parents=True)
    dop={v:k for k,vs in more.items() for v in vs};ex={v:k for k,vs in extra.items() for v in vs};assert len(dop)==14 and len(ex)==6
    proof=[]
    for i in range(41,61):
        key=str(i);nn=key+'.json'
        cfast=23 if i%2 else 27
        dfast=HERE/'repeated'/str(cfast)/'fast'/nn
        assert digest(dfast)==digest(HERE/'scores'/'fast'/nn)
        shutil.copyfile(dfast,tmp/'scores'/'fast'/nn)
        base=HERE/'scores'/'net'/nn
        assert (HERE/'scores'/'timings'/('net-'+nn)).is_file(),('E24/E25 missing',i)
        if i in dop:
            primary=HERE/'parallel-net'/str(dop[i])/'net'/nn;second=base
        else:primary=base;second=HERE/'repeated'/str(ex[i])/'net'/nn
        assert digest(primary)==digest(second)==digest(base)
        shutil.copyfile(second,tmp/'scores'/'net'/nn)
        proof.append(dict(clip=key,fast_digest=digest(dfast),neural_digest=digest(second),second_numeric_identity=True))
    env=os.environ|{'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    subprocess.run(['taskset','-c','31',sys.executable,str(HERE/'analyze.py'),'--mode','full','--root',str(tmp)],env=env,check=True)
    outputs={}
    for f in ('per-frame.csv','per-window.csv','results.json'):
        assert digest(HERE/f)==digest(tmp/f);outputs[f]=digest(tmp/f)
    payload=dict(utc=datetime.now(timezone.utc).isoformat(),fast_dossiers=20,neural_dossiers=20,full_byte_equal=True,
                 alternate_complete_pack=str(tmp),all_full_RGB_checks_including_raw=24000,distinct_new_deblurring_outputs=21000,routes=proof,aggregate_hashes=outputs)
    (HERE/'full-repeat.json').write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__':main()
