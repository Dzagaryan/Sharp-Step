from pathlib import Path
import hashlib
def save(name,paths):
    with Path(name+'.sha256').open('w') as out:
        for p in sorted(set(map(Path,paths))):
            with p.open('rb') as inp:h=hashlib.file_digest(inp,'sha256').hexdigest()
            out.write(f'{h}  {p}\n')
inputs=[p for p in Path('cases').rglob('*') if p.is_file()]
inputs.extend(Path('../north-star-motion-dev-v1').glob('model-*-*_joint.npz'))
inputs.extend(Path(x) for x in ('../north-star-wall-clock-v1/tile_noise.py','../../control_gs/render.py','../../control_gs/active_servo.py','../../control_gs/photon_restore.py','../../control_gs/stream_restore_gs.py','../../assets/go2-rough/SHA256SUMS','../north-star-visual-correction-deadline-dev-v1/optics_scene.py','../north-star-visual-correction-deadline-dev-v1/native.py','../north-star-visual-correction-deadline-dev-v1/score.py'))
save('physical',inputs)
save('completed',('registration.sha256','collector.sha256','scoring.sha256','replication-scope.sha256','physical.sha256','README.md','results.json','centers.csv','replication.json','report.py','replicate.py','seal.py','reproduce.sh'))
