"""Independent, exact integer clock oracle for every CSV cell. One tick = 1/6 ms."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
with (HERE/'all-profiles.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==13608
checked=0
for row in rows:
    names=('imu','encoder','contact')
    periods=[6000//int(row[k+'_hz']) for k in names]
    phases=[6*int(row[k+'_phase_ms']) for k in names]
    label=row['delivery']
    lags=[6*int(label.removeprefix('all'))]*3 if label.startswith('all') else [
        6*int(label[len(k):]) if label.startswith(k) else 0 for k in names]
    wait=[];fresh=[0,0,0];timeouts=0
    for frame in range(84):
        end=200*frame+100+3*(int(row['exposure_ms'])+8)
        raw=end+6*int(row['raw_overhead_ms'])
        arrival=[]
        for period,phase,lag in zip(periods,phases,lags):
            measurement=phase+max(0,-((phase-end)//period))*period
            arrival.append(measurement+lag if measurement<=2800*6 else 10**9)
        release=min(max(raw,*arrival),raw+150)
        wait.append(release-raw)
        timeouts+=max(arrival)>release
        for idx,t in enumerate(arrival):
            fresh[idx]+=t<=release
    assert abs(sorted(wait)[79]/6-float(row['p95_wait_ms']))<1e-7
    assert abs(sum(wait)/(84*6)-float(row['mean_wait_ms']))<1e-7
    assert timeouts==int(row['timeout_frames'])==84-int(row['all_fresh_frames'])
    assert fresh==[int(row[name+'_fresh_frames']) for name in names]
    checked+=84
print(json.dumps(dict(profile_rows=len(rows),frame_conditions_verified=checked,integer_tick_ms='1/6')))
