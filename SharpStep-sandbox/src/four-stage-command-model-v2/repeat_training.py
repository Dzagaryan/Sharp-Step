"""Re-fit without touching published weights, then compare every frozen model array and its archive bytes."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import fit

published=fit.HERE
with TemporaryDirectory() as temporary:
    fit.HERE=Path(temporary)
    fit.train_ridge();fit.train_mlp()
    hashes={}
    for name in ('ridge','mlp10','mlp20','mlp30'):
        a=published/(name+'.npz');b=fit.HERE/(name+'.npz')
        with np.load(a) as x,np.load(b) as y:
            assert x.files==y.files
            for k in x:np.testing.assert_array_equal(x[k],y[k])
        assert a.read_bytes()==b.read_bytes()
        hashes[name]=sha256(a.read_bytes()).hexdigest()
(published/'retraining.json').write_text(json.dumps(hashes,indent=2)+'\n')
