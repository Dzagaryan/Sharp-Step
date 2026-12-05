"""Summarize complete, matched 30-Hz real-time replays, including dropped frames."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
files=['timing-counterbalanced.json','timing-control-arms.json']
records=defaultdict(list)
for name in files:
    for row in json.loads((here/name).read_text())['arms']:
        records[row['decoder']+'/'+row['forecaster']].append(row)
out={}
for name,rows in records.items():
    assert len(rows)==2 and all(r['scheduled']==150 for r in rows)
    emitted=sum(r['output'] for r in rows)
    done=sum(r['within_one_period_from_center'] for r in rows)
    out[name]={'scheduled':300,'emitted':emitted,'replaced':300-emitted,'too_late_among_emitted':emitted-done,
               'on_time':done,'percent_on_time':done/3,'enrolled_at_99_percent':done>=297,
               'p95_center_to_output_each_ms':[r['center_to_output_ms']['p95'] for r in rows],
               'p50_service_each_ms':[r['service_ms']['p50'] for r in rows],
               'p95_service_each_ms':[r['service_ms']['p95'] for r in rows]}
report={'unit':'One continuous host CPU 30Hz replay, repeated in two orders. Central-to-output p95 conditions on emitted outputs, while missed/replaced frames fail deadline and remain in the binary endpoint.',
        'n_real_wall_scheduled_frames':sum(v['scheduled'] for v in out.values()),
        'CPU':'Intel Core i9-14900KF (32 logical cores), 4 PyTorch threads, OpenCV and BLAS 1, concurrent unrelated Isaac Sim/restoration jobs; no isolated host reservation.',
        'GPU':'PyTorch 2.8.0+cu128 returned cuda.is_available()==False, no /dev/nvidia* and nvidia-smi driver unavailable. GPU runtime unmeasured.',
        'source':'384x216 native RGB8 GS20 train 09 from memory, 150 consecutive frames over 5s per repeat. Causal controller/sensor histories are computed per admitted frame. Capture close/readout offset exactly 10ms to the shared exposure center. Empty waiting slot accepts newest arriving frame. Real camera generation and downstream action use are outside this clock.',
        'input_sha256':{n:sha256((here/n).read_bytes()).hexdigest() for n in files},'arms':out}
(here/'timing-summary.json').write_text(json.dumps(report,indent=2)+'\n')
