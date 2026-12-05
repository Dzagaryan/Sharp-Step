from pathlib import Path
import json,time
here=Path(__file__).resolve().parent;source=here.parent/'pointing-model/optimized'
while True:
    try:
        report=json.loads((source/'results.json').read_text());design=json.loads((source/'design.json').read_text())
        assert len(design['clips'])==72 and all(k in report for k in ['nominal','transfer'])
        assert all((source/'runs'/s['clip_id']/m/'metrics.json').is_file() for s in design['clips'] for m in ('gyro_visual','learn_visual','learn_gyro'))
        break
    except (OSError,ValueError,AssertionError):time.sleep(6)
print('Full closure verified.')
