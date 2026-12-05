from pathlib import Path
import hashlib
def save(name,paths):
    with Path(name+'.sha256').open('w') as out:
        for p in sorted(set(map(Path,paths))):
            with p.open('rb') as f:d=hashlib.file_digest(f,'sha256').hexdigest()
            out.write(f'{d}  {p}\n')
inputs=[p for n in ('calibration','cases') for p in Path(n).rglob('*') if p.is_file()]
inputs.extend(Path('../north-star-motion-dev-v1').glob('model-*-*_joint.npz'))
inputs.extend(Path(p) for p in ('../north-star-wall-clock-v1/tile_noise.py','../north-star-visual-correction-deadline-dev-v1/score.py','../north-star-continuous-correction-dev-v1/results.json','../../control_gs/render.py','../../control_gs/active_servo.py','../../control_gs/photon_restore.py','../../control_gs/stream_restore_gs.py','../../assets/go2-rough/SHA256SUMS'))
save('inputs',inputs)
save('completed',('calibration-registration.sha256','registration.sha256','collector.sha256','scoring.sha256','inputs.sha256','bounds.json','results.json','centers.csv','calibration-results.json',
    'radiance-audit.json','replication.json','README.md','report.py','audit_render.py','reproduce.sh','seal.py'))
