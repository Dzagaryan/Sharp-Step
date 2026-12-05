from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
HERE=Path(__file__).resolve().parent
paths=['REGISTRATION.md','SCORE_PROTOCOL.md','design.json','make_design.py','measure.py','native.py','stop_collect.py','optical.py','lamp_detector.py','lamp-registration.sha256',
 '../north-star-preview-forks-v1/fork_collect.py','../north-star-collider-scene-dev-v1/scene_v2.py','../north-star-collider-scene-dev-v1/design.json','../north-star-wall-clock-v1/tile_noise.py','../north-star-wall-clock-v1/scene_avx2_gather.cpp',
 '../../control_gs/render.py','../../control_gs/motions_isaac.py','../../control_gs/photon_restore.py','../../assets/go2-rough/policy.pt','../../assets/go2-rough/go2.usd']
manifest=HERE/'registration.sha256';assert not manifest.exists()
manifest.write_text(''.join(f'{hashlib.sha256((HERE/n).read_bytes()).hexdigest()}  {n}\n' for n in paths))
(HERE/'registered-utc.txt').write_text(datetime.now(timezone.utc).isoformat()+'\n')
print(hashlib.sha256(manifest.read_bytes()).hexdigest())
