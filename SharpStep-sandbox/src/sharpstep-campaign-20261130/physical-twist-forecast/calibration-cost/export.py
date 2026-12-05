from pathlib import Path
import hashlib
import json
import pickle
import tarfile
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    conf=json.loads((HERE/'selection.json').read_text())
    path=HERE/'weights.pkl';assert hashlib.sha256(path.read_bytes()).hexdigest()==conf['sha256']
    with path.open('rb') as f:models=pickle.load(f)
    values={}
    for ab,key in [('short','30_prefix'),('full','all_prefix')]:
        for op in ('sensor','current'):
            values.update({f'{ab}_{op}_{k}':v for k,v in models[key][op]['fixed'].items()})
    out=HERE/'anymal_forecast';np.savez_compressed(out/'weights.npz',**values)
    with tarfile.open(HERE/'sharpstep-anymal-forecast.tar.gz','w:gz') as f:
        for path in sorted(out.iterdir()):
            if path.is_file():
                f.add(path,arcname='anymal_forecast/'+path.name)
if __name__=='__main__':main()
