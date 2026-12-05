"""Freeze classifier, references and source files before new-cohort optical outcomes."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
P=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    if (P/'FROZEN.json').exists():raise SystemExit('Already frozen')
    d=dict(frozen=datetime.now(timezone.utc).isoformat(),candidate='inverse + correct specialist on strong fields only',
        sample_hz=200,exposure_ms=20,delivery_delay_ms=0,p75_cutoff=2.2360680103302,dimensions=[216,384,3],
        seed_adapter=215697,seed_base=71103,
        weight_sha256={p.stem:digest(p) for p in sorted(P.glob('*.pt'))},
        source_sha256={s:digest(P/s) for s in ['scorer.py','adapter.py','cohort.py','reference.py','deepgyro_ref.py',
                    'firstblind_ref.py','photon_filter.py','student_model.py']},
        deepgyro_sha256='292321e8e4c717098df2c31781eb8911ebf27ea3f7465b181c28560af129a7c8',
        plan_sha256=digest(P.parent/'confirmation/PLAN.md'),
        development_protocol_sha256=digest(P.parent/'PROTOCOL.md'),
        cpu_method='interleaved 100 old VAL packet-to-complete uint8 RGB events, 8 warmups per model, cores 10,12,14, 3 threads')
    (P/'FROZEN.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
