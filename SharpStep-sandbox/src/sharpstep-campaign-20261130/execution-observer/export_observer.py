from pathlib import Path
import hashlib
import json
import sys
import tarfile
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
frozen = json.loads((HERE/'frozen.json').read_text())
src = HERE/'models.joblib'
assert hashlib.sha256(src.read_bytes()).hexdigest()==frozen['sha256']
data = {}
for k,(model,_) in joblib.load(src).items():
    if model.mode == 'constant':
        assert int(k.split('/')[0])<=0
        continue
    assert model.mode=='logistic'
    scale,logit = model.logistic.steps[0][1],model.logistic.steps[1][1]
    assert np.array_equal(logit.classes_,[0,1])
    key = k.replace('/','_')
    for field,v in [('mean',scale.mean_),('scale',scale.scale_),('coef',logit.coef_[0]),('bias',logit.intercept_)]:
        data[key+'_'+field] = v
root = HERE/'execution_observer'
np.savez_compressed(root/'weights.npz',**data)
files = ["__init__.py","inference.py","README.md","weights.npz"]
manifest = ''.join(hashlib.sha256((root/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in files)
(root/'manifest.sha256').write_text(manifest)
with tarfile.open(HERE/'sharpstep-execution-observer.tar.gz','w:gz') as archive:
    for name in files + ['manifest.sha256']:
        archive.add(root/name,arcname='execution_observer/'+name,recursive=False)
