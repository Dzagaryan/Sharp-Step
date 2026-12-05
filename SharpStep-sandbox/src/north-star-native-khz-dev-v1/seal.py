"""Контрольные суммы сырых данных, оценочных голов и физических рендеров."""
from pathlib import Path
import hashlib,json
def seal(files,name):
    with Path(name+'.sha256').open('w') as out:
        for f in sorted(set(map(Path,files))):
            with f.open('rb') as fd:digest=hashlib.file_digest(fd,'sha256').hexdigest()
            out.write(f'{digest}  {f}\n')
inputs=[p for p in Path('cases').rglob('*') if p.is_file()]+[p for p in Path('infrastructure-attempts').rglob('*') if p.is_file()]
archive=json.load(open('archive.json'))
for case in archive['clock_cases']:
    p=Path('..')/case['source'];inputs.extend([p,p.with_name('metadata.json')])
inputs.append(Path('..')/archive['matched_pair']['path'])
inputs += [Path('../north-star-motion-dev-v1')/f'model-{k}-{m}_joint.npz' for k in ('nominal','preopen') for m in ('S','C')]
inputs.extend(Path(x) for x in ('../north-star-native-clock-v1/results.json','../north-star-absolute-shutter-dev-v1/threshold.json','../north-star-absolute-shutter-dev-v1/policy.py','../north-star-collider-scene-dev-v1/scene_v2.py','../north-star-collider-scene-dev-v1/design.json','../north-star-radiance-readout-dev-v1/libslice.so','../north-star-wall-clock-v1/tile_noise.py','../../control_gs/photon_restore.py','../../restoration/evaluate_feature_tracks.py','../../control_gs/render.py','../../restoration/study_protocol.json'))
seal(inputs,'inputs')
files=list(Path('optical-cases').glob('*.json'))+[Path(p) for p in ('README.md','archive_audit.py','archive.json','frames.csv','results.json','optics.json','report.py','reproduce.sh','seal.py','registration.sha256','collector.sha256','scoring.sha256','optics-code.sha256','inputs.sha256')]
seal(files,'completed')
