"""Refresh held-out RGB reports after a signed scene rebuild, retaining old results."""
import hashlib
import json
from pathlib import Path
from shutil import copy2

from gs_predict import HERE, PACKAGE
from gs_wiener import run as fixed_wiener
from gs_residual import fit, evaluate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    manifest=PACKAGE/'manifest.json'
    clearance=PACKAGE/'validation-clearance.json'
    validation=PACKAGE/'validation-result.json'
    assert json.loads(clearance.read_text())['passed']
    old=HERE/'superseded-before-camera-clearance';old.mkdir(exist_ok=True)
    paths=['gs-validation-wiener.json','gs-validation-residual.json','gs-residual-model.json','secondary-freeze.sha256']
    for name in paths:
        if not (old/name).exists():copy2(HERE/name,old/name)
    old_model=digest(HERE/'gs-residual-model.json')
    all_hash={}
    for split,start,end in [('train',1,41),('validation',41,51)]:
        for index in range(start,end):
            clip=f'{index:02d}';meta=json.loads((PACKAGE/'clips'/f'{clip}.json').read_text())
            image_path=meta['frames'];expected=meta['artifact_sha256'][image_path]
            assert digest(PACKAGE/image_path)==expected
            all_hash[clip]=expected
    stale=[]
    for path in (HERE/'gs-validation-wiener-clips').glob('*.json'):
        if json.loads(path.read_text())['frames_sha256']!=all_hash[path.stem]:
            stale.append(path.stem);path.replace(old/('wiener-'+path.name))
    fixed_wiener('validation');fit();evaluate('validation')
    report=dict(final_rgb_manifest_sha256=digest(manifest),clearance_sha256=digest(clearance),
                validation_sha256_at_finish=digest(validation),validation_passed_at_finish=json.loads(validation.read_text())['passed'],
                verified_train_validation_frames_npz=all_hash,stale_fixed_wiener_episodes=stale,
                prior_residual_model_sha256=old_model,final_residual_model_sha256=digest(HERE/'gs-residual-model.json'))
    (HERE/'rgb-release-refresh.json').write_text(json.dumps(report,indent=2)+'\n')
