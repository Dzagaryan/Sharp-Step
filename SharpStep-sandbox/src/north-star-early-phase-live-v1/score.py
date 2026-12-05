"""Audit the assigned center phase, causal PRE/POST, issued frame and coupled motor writes."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
old = ROOT.parent/'north-star-phase-live-v1/score_phase.py'
spec = importlib.util.spec_from_file_location('phase_replay', old)
phase = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase)
D = phase.read(ROOT/'design.json')
phase.ROOT = ROOT
phase.D = D
phase.SPECS = {s['clip_id']:s for s in D['clips']}
phase.ARM = D['arms']
SC = ROOT/'scores'


def clocks():
    phase.core.ROOT = phase.EDGE
    phase.core.D = D
    phase.core.SPECS = phase.SPECS
    c = {}
    for route, branch in D['assignments']:
        for dose in D['calibration_doses_ms']:
            k = (route, branch, dose)
            name = '-'.join(map(str, k))
            one = phase.core.clock_cell(k)
            assert one == phase.read(phase.EDGE/'scores-clock'/(name+'.json'))
            one['state_hashes'] = phase.full_physics(phase.EDGE/'clock'/name)
            c[k] = one
    return c


def matched_slots(a, b):
    """Count native actuator ticks using equal frame ids and a common nominal clock."""
    an = np.asarray(a['measurements']['native'], dtype=float) + 1000 * D['camera_phase_s'][a['arm']]
    bn = np.asarray(b['measurements']['native'], dtype=float) + 1000 * D['camera_phase_s'][b['arm']]
    keep = np.isfinite(an) & np.isfinite(bn)
    delta = (bn[keep] - an[keep])/20.
    np.testing.assert_allclose(delta, np.round(delta), atol=1e-8)
    indices = np.flatnonzero(keep)
    ticks = np.round(delta).astype(int)
    return dict(earlier=indices[ticks>0].tolist(), same=indices[ticks==0].tolist(),
                later=indices[ticks<0].tolist(), unpaired=np.flatnonzero(~keep).tolist())


def scenario(raw, schedule, route, kind):
    selected = [row for row in raw if row['route']==route and row['kind']==kind]
    return next(row for row in selected if row['arm']==schedule)


def summarize():
    c = clocks()
    shots = [phase.read(SC/('-'.join(row)+'.json')) for row in D['order']]
    for shot in shots:
        shot['budget'] = phase.paired_budget(shot, c)
    by_route = {}
    pairs = [('Pm6','Sm6'), ('P0','S0'), ('Sm6','S0'), ('Pm6','P0'), ('Pm6','S0')]
    for route, branch in D['assignments']:
        sib = [s for s in shots if s['route']==route]
        assert len({tuple(s['physics_prefix']) for s in sib}) == 1
        for phase_name in ('0','m6'):
            group = [s for s in sib if s['arm'][1:] == phase_name]
            assert len(group)==4 and len({s['quality']['reference_sha'] for s in group})==1
            for i,a in enumerate(group):
                for b in group[:i]:
                    for aa,bb in zip(a['pre_event_rgb'], b['pre_event_rgb'], strict=True):
                        if aa[:2] == bb[:2]:
                            assert aa == bb
        by_route[route] = {}
        for kind in ('go','stop'):
            values = {}
            for arm in D['arms']:
                row = scenario(sib,arm,route,kind)
                values[arm] = {k:row[k] for k in ('brake','budget','quality','override','fallback','fps','acks','false_ids')}
                values[arm]['p95_common'] = phase.core.p95(row['measurements']['common'])
                values[arm]['p95_own'] = phase.core.p95(row['measurements']['center'])
            slot = {a+'_vs_'+b:matched_slots(scenario(sib,a,route,kind),scenario(sib,b,route,kind)) for a,b in pairs}
            by_route[route][kind] = dict(arms=values, matched_native_actuator_frame_ids=slot)
    arms = {arm:phase.aggregate_arm([s for s in shots if s['arm']==arm]) for arm in D['arms']}
    totals = dict(live=len(shots), calibrated=len(c), frames=sum(s['assigned'] for s in shots),
                  acks=sum(s['acks'] for s in shots), actors=sum(s['actor_writes'] for s in shots),
                  doses_matched=sum(s['budget']['exact_twin'] for s in shots), probes=sum(len(s['probes']) for s in shots),
                  fallbacks=sum(len(s['fallback']) for s in shots))
    contrasts = {}
    for a,b in pairs:
        qa,qb=[arms[arm]['stop']['quality']['available'] for arm in (a,b)]
        contrasts[a+'_vs_'+b] = dict(common_ms=arms[b]['stop']['p95']['common']-arms[a]['stop']['p95']['common'],
            own_ms=arms[b]['stop']['p95']['center']-arms[a]['stop']['p95']['center'],
            epe_gain=qb['epe']-qa['epe'] if qa['epe'] is not None and qb['epe'] is not None else None,
            retention_delta_pp=100*(qa['retention']-qb['retention']) if qa['retention'] is not None and qb['retention'] is not None else None,
            full_psnr_delta=qa['full_db']-qb['full_db'], crop_psnr_delta=qa['crop_db']-qb['crop_db'],
            paired_slot_counts={key:sum(len(z['stop']['matched_native_actuator_frame_ids'][a+'_vs_'+b][key])
              for z in by_route.values()) for key in ('earlier','same','later','unpaired')})
    phase.save(ROOT/'results.json', dict(totals=totals, arms=arms, by_route=by_route, contrasts=contrasts))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('cases','summary'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--follow', action='store_true')
    args=parser.parse_args()
    if args.stage=='summary':
        summarize()
        return
    SC.mkdir(exist_ok=True)
    for row in D['order'][args.shard::args.count]:
        path=ROOT/'cases'/'-'.join(row)
        while args.follow and not (path/'finished.txt').exists() and not (path/'failed.txt').exists():
            time.sleep(2)
        assert (path/'finished.txt').is_file(), row
        shot=phase.score_case(row, ROOT)
        phase.save(SC/('-'.join(row)+'.json'), shot)


if __name__=='__main__':
    main()
