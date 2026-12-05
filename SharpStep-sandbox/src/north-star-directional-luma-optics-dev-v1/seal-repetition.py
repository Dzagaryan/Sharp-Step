"""Certify the fresh directory named by the successful reproduction command."""
import json
from hashlib import sha256
from pathlib import Path
from datetime import datetime,timezone
here=Path(__file__).resolve().parent
marker='21 case dossiers, statistics and both CSV files are identical. New run: '
log=(here/'repeat.log').read_text().strip()
if not log.startswith(marker):raise RuntimeError('uncompleted repetition')
fresh=Path(log.removeprefix(marker))
files=[p.relative_to(here) for p in sorted((here/'scores').glob('*.json'))]+list(map(Path,['results.json','per-frame.csv','per-window.csv']))
assert len(files)==24
digests={}
for rel in files:
    a=sha256((here/rel).read_bytes()).hexdigest()
    assert sha256((fresh/rel).read_bytes()).hexdigest()==a
    digests[str(rel)]=a
(here/'reproduction.json').write_text(json.dumps(dict(files=len(files),strict_all_bytes_equal=True,digests=digests,rerendered_dense_frames=1296,reused_verified_confirm_centers=1224,fresh_directory=str(fresh),checked_utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
