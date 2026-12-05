"""Summarize complete experiments without counting repeated frames as independent starts."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent


def read(folder,file):
    return json.loads((RUNS/folder/file).read_text())


opt=read('four-stage-rates-optics-v1','results.json')
async_test=read('four-stage-async-comparison-v1','results.json')['primary']
passes={}
for policy in ('adaptive','fixed'):
    for arm in ('B','V'):
        cells=[c for name,c in opt['contrasts'].items() if name.startswith(f'{arm}_{policy}_')]
        assert len(cells)==36
        passes[f'A_vs_{arm}_{policy}']=dict(profiles=len(cells),both=sum(c['quality_bounds'] and c['rgb_time_bound'] for c in cells))
    cells=[c for name,c in async_test.items() if name.startswith(policy+'_')]
    assert len(cells)==36
    passes[f'B_vs_V_{policy}']=dict(profiles=len(cells),both=sum(c['pass_both'] for c in cells))

folders=['four-stage-rates-live-v1','four-stage-rates-live-slowall-v1','four-stage-rates-live-50hz-v1']
starts=set()
seeds=set()
native={}
for folder in folders:
    design=read(folder,'design.json')
    routes=design['clips']
    assn=[tuple(x) for x in design['assignments']]
    assert len(assn)==len(set(assn))
    assert all((RUNS/folder/'cases'/('-'.join(x))/'finished.txt').is_file() for x in assn)
    ids={r['clip_id'] for r in routes}
    new_seeds={r['seed'] for r in routes}
    assert len(new_seeds)==len(routes)==len(ids)
    assert not starts&ids and not seeds&new_seeds
    starts.update(ids);seeds.update(new_seeds)
    native[folder]=dict(starts=len(routes),runs=len(assn),scheduled=len(assn)*len(design['primary_frame_ids']))

slow=read(folders[1],'summary.json')
mid=read(folders[2],'verdict.json')
assert len(slow['routes'])==16 and len(slow['cases'])==24
assert mid['paired_support']==8
for gate,threshold in mid['thresholds'].items():
    m,lo,hi=mid['intervals'][gate]
    assert mid['bounds'][gate] == (hi<=threshold if gate=='epe' else lo>=threshold)
    assert lo<=m<=hi
assert mid['passes'] == (all(mid['bounds'].values()) and mid['paired_engineering']==8)
visual=read('four-stage-khz-image-v1','results.json')
short=read('four-stage-prepare-ahead-v1','results.json')
source=dict(primary_optical_unique_frames=240,optical_routes=10,near_supported_routes=6,
            near_points=sum(row[1] for row in opt['support_by_route']),near_windows=sum(row[2] for row in opt['support_by_route']))
assert source['near_points']==220 and source['near_windows']==11
data=dict(registered_bounds=dict(rgb_and_motor_gain_ms=5,psnr_full_and_crop_loss_db=.1,near_epe_excess_px192=.020,retention_loss_pp=3),
          optical=source,profile_counts=passes,
          khz_replication=dict(independent_starts=2,scheduled=504,near_features=sum(row['points'] for row in visual['support'].values())),
          prepare_ahead_ms=short['differences']['A early minus same-forecast-after-raw']['from_center_ms'],
          prepare_ahead_sign='early minus after RAW; negative means earlier',
          native=native,independent_native_starts=len(starts),
          total_primary_native_runs=sum(x['runs'] for x in native.values()),
          total_primary_native_scheduled=sum(x['scheduled'] for x in native.values()),
          slowall_paired=slow['phases'],prospective_50hz=mid,
          task_specific_last_safe_action_deadline='unmeasured')
(HERE/'acceptance.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
