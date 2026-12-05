"""Compare independently reconstructed geometry, coordinates, and per-phase counts."""
from pathlib import Path
import json
import sys
R = Path(__file__).resolve().parents[2]
v = json.loads(Path(sys.argv[1]).read_text())
q = json.loads((R / 'north-star-point-time-sensor-rates-v1' / 'results.json').read_text())
diffs = []
result = {}
for row in q['route_records'] + q['technical']:
    key = row['clip'] + '_H'
    ours = v[key]['profiles']
    for f in row['observations']:
        label = f"{f['rate_hz']}_{f['delay_ms']}_{f['phase']}"
        if label not in ('200_0_0', '10_20_0', '10_20_10'):
            continue
        for m, stat in f['methods'].items():
            own = ours[label + '__' + m]
            for x, y in [('good', 'good'), ('timely', 'within_frozen_period'), ('penalty', 'penalty')]:
                diffs.append(abs(own[x] - stat[y]))
cases = {k: {'n': r['native_predictions'], 'max_abs_px': r['native_max_abs_widepx'], 'lost': len(r['missing_source_or_ray']), 'lost_with_motor_5x5_material': len(r['missing_source_ray_or_5x5_material'])} for k, r in v.items()}
result.update(n_compared=len(diffs), max_numeric=max(diffs), all_native_coordinates=sum((a['n'] for a in cases.values())), max_native_px=max((a['max_abs_px'] for a in cases.values())), cases=cases)
assert max(diffs) < 1e-12
for s in q['profiles']:
    if (s['rate_hz'], s['delay_ms']) not in ((200, 0), (10, 20)):
        continue
    result[f"{s['rate_hz']}hz+{s['delay_ms']}ms"] = {m: {k: row[k] for k in ('good', 'within_frozen_period', 'penalty')} for m, row in s['methods'].items()}
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + '\n')
print(result['n_compared'], result['max_numeric'], result['all_native_coordinates'], result['max_native_px'])
