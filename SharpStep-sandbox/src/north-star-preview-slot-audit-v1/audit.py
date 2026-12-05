"""Pair the existing S/P exposures, signed yaw packets, motor writes and controller polls."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from math import ceil

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'north-star-window-command-live-v1'
DEPS = {}
FRAME_FILES = ['identity.json', 'bus.json', 'controller.json', 'vision/camera.json',
               'vision/poll-events.json', 'vision/optical-ingress.json', 'wall-clock.json',
               'actual-actions.npz', 'body-truth.npz']


def read(p):
    return json.loads(p.read_text())


def sha(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def serial(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def register(path):
    DEPS[path.relative_to(SOURCE)] = sha256(path.read_bytes()).hexdigest()


def load(route, direction, arm, rate, fps):
    p = SOURCE / 'cases' / f'{route}-{direction}-{arm}-stop'
    for name in FRAME_FILES:
        register(p / name)
    ident, bus, controller, cam, polls, ingress, wall = [read(p / n) for n in FRAME_FILES[:7]]
    assert ident['route'] == route and ident['branch'] == direction and ident['arm'] == arm
    assert cam['post_modalities'] == 'S' and set(ingress['signals']) == {'joint', 'imu', 'stance'}
    writes = {e['kind']: e for e in bus['events'] if e['kind'] != 'motor_written'}
    send, motor = writes['issued'], writes['motor_received']
    assert send['packet'] == motor['packet'] and send['wire_sha256'] == motor['wire_sha256']
    packet = send['packet']
    receipt = writes.get('observer_received')
    assert bool(receipt) == (arm == 'P')
    if receipt:
        assert receipt['packet'] == packet and receipt['wire_sha256'] == send['wire_sha256']
    with np.load(p / 'actual-actions.npz') as a, np.load(p / 'body-truth.npz') as b:
        native, host, actor, joint, command = [a[n].copy() for n in ('applied_s', 'applied_host_monotonic_s', 'raw_actor_12', 'processed_joint_targets_12', 'command_body_3')]
        body_t = b['time_s'].copy()
        body = np.column_stack([b[n] for n in ('root_pos_w', 'root_quat_wxyz', 'lin_vel_w')])
    assert len(native) == len(polls['ticks']) - 1 and actor.shape == joint.shape == (len(native), 12)
    for e in (e for e in bus['events'] if e['kind'] == 'motor_written'):
        j = round(rate * e['sim_s'])
        assert sha(actor[j]) == e['actor_sha256'] and sha(joint[j]) == e['joint_sha256']
        assert np.array_equal(command[j], e['actual_body'])
    consumed = {}
    for j, pol in enumerate(polls['ticks']):
        for i in pol['consumed_ids']:
            assert i not in consumed
            consumed[i] = j
    rows = []
    for i, (r, clock) in enumerate(zip(cam['frames'], wall['frames'], strict=True)):
        center = (i + 0.5) / fps
        prep = cam['preparations'][str(i)]
        choice = prep['candidate']
        active = bool(receipt and receipt['sim_s'] <= prep['native_lock_s'] + 1.e-10 and packet['yaw_rad_s'] and packet['apply_sim_s'] <= center < packet['end_sim_s'])
        assert choice['plan_active'] == active
        sensor_short = choice['sensor_ready'] and choice['score_px'] >= 1.913800640424501
        assert choice['sensor_short'] == sensor_short
        assert choice['plan_override'] == (active and not sensor_short)
        ms = r['exposure_ms']
        assert ms == prep['ms'] == choice['ms'] == (2 if active or sensor_short else 8)
        assert i == r['frame_id'] == clock['frame_id'] and abs(center-r['center_s']) < 1.e-9
        assert prep['native_called_s'] <= r['open_s'] and prep['native_lock_s'] == choice['cutoff_s']
        end = round(200 * r['complete_native_s']) / 200
        assert abs(end - np.ceil(200 * (center + ms / 2000) - 1.e-9) / 200) < 1.e-9
        slot = consumed.get(i)
        assert (slot is None) == (r['ack_native_s'] is None)
        if slot is None:
            time_ms = None
        else:
            assert abs(slot / rate - native[slot]) < 1.e-8 and native[slot] == r['ack_native_s']
            assert host[slot] == r['ack_wall_s'] and sha(actor[slot]) == r['ack_actor_sha256']
            assert r['enhanced_sha'] == r['consumer_rgb_sha256']
            assert r['enhanced_ready_wall_monotonic_s'] <= r['publish_before_wall_s'] <= r['poll_wall_s'] <= host[slot]
            time_ms = 1000 * (host[slot] - wall['epoch_monotonic_s'] - center)
            assert abs(time_ms - clock['scheduled_center_to_ack_ms']) < 1.e-5
        ideal = int(np.ceil(rate * end - 1.e-8))
        poll_end = polls['ticks'][ideal]['exit_wall_s']
        stages = {'linear':'linear_ready_wall_monotonic_s', 'raw':'raw_ready_wall_monotonic_s',
                  'enhanced':'enhanced_ready_wall_monotonic_s', 'publish':'publish_before_wall_s'}
        slack = {k: 1000 * (poll_end - r[v]) for k,v in stages.items()}
        rows.append(dict(id=i, center=center, ms=ms, lock=prep['native_lock_s'], received=choice['receipt_seen'],
                         override=choice['plan_override'], sensor_short=sensor_short, sensor_score=choice['score_px'],
                         native_end=end, optimistic_tick=ideal, poll_slack_ms=slack, tick=slot,
                         enhanced=r['enhanced_sha'], host_ms=time_ms, decision=r['decision']))
    brake = controller['actual_stop_write']
    if brake:
        i = brake['frame_id']; t = round(rate * brake['native_s'])
        assert sha(actor[t]) == brake['actor_sha256'] and sha(joint[t]) == brake['joint_sha256']
        assert rows[i]['tick'] == t and rows[i]['decision'] == 'stop'
        assert np.all(command[t:] == 0)
        brake = dict(id=i, tick=t)
    return dict(rows=rows, sent=send['sim_s'], receipt=receipt['sim_s'] if receipt else None, packet=packet,
                weights=cam['source_sha256'], native=native, actor=actor, command=command, joint=joint,
                body_t=body_t, body=body, ingress=ingress['signals'], brake=brake)


def first_diff(a, b):
    mask = np.flatnonzero(np.any(a != b, axis=1))
    return int(mask[0]) if mask.size else None


def p95(values):
    if not values:
        return None
    value=sorted(float('inf') if v is None else v for v in values)[ceil(.95*len(values))-1]
    return value if np.isfinite(value) else None


def summary(rows):
    delta = [r['tick_gain'] for r in rows if r['tick_gain'] is not None]
    out = dict(n=len(rows), paired=len(delta), short=sum(r['s_ms'] == 8 and r['p_ms'] == 2 for r in rows),
               earlier=sum(d > 0 for d in delta), same=delta.count(0), later=sum(d < 0 for d in delta))
    out['ideal_earlier'] = sum(r['ideal_gain'] > 0 for r in rows)
    for a in ('s', 'p'):
        out[a + '_host_p95_ms'] = p95([r[a + '_host_ms'] for r in rows])
        ns = [None if r[a + '_tick'] is None else 1000 * (r[a + '_tick'] / 50 - r['center']) for r in rows]
        out[a + '_native_p95_ms'] = p95(ns)
    return out


def main():
    for name in ('design.json', 'system.py', 'cases-records.sha256'):
        register(SOURCE / name)
    for name in ('../north-star-window-live-v1/system.py', '../north-star-window-live-v1/score.py',
                 '../north-star-window-policy-v1/window_schedule.py'):
        register(SOURCE / name)
    design = read(SOURCE / 'design.json')
    rate, fps = design['control_hz'], design['fps']
    assert rate == 50 and fps == 30
    pairs, all_rows = {}, []
    for spec in design['clips']:
        route = spec['clip_id']
        for direction in design['branches']:
            pair = f'{route}-{direction}'
            s, p = [load(route, direction, a, rate, fps) for a in ('S','P')]
            assert p['packet'] == s['packet'] and p['sent'] == s['sent'] and p['weights'] == s['weights']
            assert np.array_equal(s['native'], p['native']) and np.array_equal(s['body_t'], p['body_t'])
            first = {k: first_diff(s[k], p[k]) for k in ('command', 'actor', 'joint', 'body')}
            onset, end = [p['packet'][k] for k in ('apply_sim_s', 'end_sim_s')]
            frac = np.logical_and(p['native'] >= onset - 1.e-9, p['native'] < end - 1.e-9)
            np.testing.assert_allclose(p['command'][frac,2],p['packet']['yaw_rad_s'], atol=1e-6)
            same_t = s['native'][first['command']] if first['command'] is not None else float('inf')
            for name in ('actor','joint','body'):
                index = first[name]
                if index is not None:
                    assert (s['body_t'] if name == 'body' else s['native'])[index] >= same_t - 1.e-9
            assert same_t > end
            rows = []
            for a,b in zip(s['rows'],p['rows'],strict=True):
                i,c = a['id'],a['center']
                assert i == b['id'] and c == b['center'] and a['lock'] == b['lock']
                assert a['received'] is False
                assert bool(b['received']) == (b['lock'] >= p['receipt'] - 1.e-10)
                if c < same_t - 1.e-9:
                    assert a['sensor_score'] == b['sensor_score'] and a['sensor_short'] == b['sensor_short']
                    assert (a['ms'] != b['ms']) == b['override']
                    if a['ms'] == b['ms']:
                        assert a['enhanced'] == b['enhanced']
                tick_gain = a['tick'] - b['tick'] if a['tick'] is not None and b['tick'] is not None else None
                phase = 'before' if c < onset else 'active' if c < end else 'after'
                rows.append(dict(route=route,direction=direction,frame=i,center=c,choice_lock=a['lock'],phase=phase,
                                 before_external=c < spec['signal_s'], common_physics=c < same_t-1.e-9,
                                 s_ms=a['ms'],p_ms=b['ms'],override=b['override'],s_tick=a['tick'],p_tick=b['tick'],
                                 s_host_ms=a['host_ms'],p_host_ms=b['host_ms'],tick_gain=tick_gain,
                                 ideal_gain=a['optimistic_tick']-b['optimistic_tick'],
                                 s_end_s=a['native_end'],p_end_s=b['native_end'],first_turn_two=i in (36,37),
                                 **{'p_'+k+'_poll_slack_ms':v for k,v in b['poll_slack_ms'].items()}))
            all_rows.extend(rows)
            first_new = {}
            for kind, signal in p['ingress'].items():
                later = next((j for j,t in enumerate(signal['t']) if t > onset + 1.e-9), None)
                assert later is not None
                arrival = signal['arrived'][later]
                first_new[kind] = dict(sample_s=signal['t'][later],arrival_s=arrival,
                                      first_eligible_frame=next(r['frame'] for r in rows if r['choice_lock'] >= arrival - 1.e-9))
            pairs[pair]=dict(seed=spec['seed'],packet=p['packet'],issue=p['sent'],observer=p['receipt'],signal=spec['signal_s'],
                             first_strictly_post_onset_sensor=first_new,
                             s_brake=s['brake'],p_brake=p['brake'],first_different_sample=first,
                             equal_ingress=s['ingress'] == p['ingress'],all=summary(rows),
                             shortened=summary([r for r in rows if r['override']]))
    grouped = dict(all=all_rows)
    for k in ('before','active','after'):
        grouped[k] = [r for r in all_rows if r['phase'] == k]
    for k,flag in {'window_36_47':lambda r:36 <= r['frame'] <= 47,'frame_36_37':lambda r:r['first_turn_two'],
                   'turn':lambda r:r['direction'] != 'straight','straight':lambda r:r['direction'] == 'straight',
                   'shortened':lambda r:r['s_ms']==8 and r['p_ms']==2,'unchanged':lambda r:r['s_ms']==r['p_ms'],
                   'before_external':lambda r:r['before_external'],'at_after_external':lambda r:not r['before_external'],
                   'equal_history':lambda r:r['common_physics']}.items():
        grouped[k] = [r for r in all_rows if flag(r)]
    for f in range(3):
        grouped['shortened_residue_'+str(f)] = [r for r in grouped['shortened'] if r['frame']%3==f]
    with (ROOT/'frame-pairs.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(all_rows[0]))
        writer.writeheader();writer.writerows(all_rows)
    previous={Path(p):h for h,p in (l.split('  ',1) for l in (SOURCE/'cases-records.sha256').read_text().splitlines())}
    for n,h in DEPS.items():
        if str(n).startswith('cases/'):
            assert previous[n] == h, n
    (ROOT/'inputs.sha256').write_text(''.join(f'{h}  ../{SOURCE.name}/{n}\n' for n,h in sorted(DEPS.items())))
    ideal = [r for r in grouped['shortened'] if r['ideal_gain'] > 0]
    poll={}
    for stage in ('linear','raw','enhanced','publish'):
        slack = [r['p_'+stage+'_poll_slack_ms'] for r in ideal]
        poll[stage] = dict(n=len(slack),available_by_poll_exit=sum(v>=0 for v in slack),
                           slack_ms=dict(min=min(slack),median=float(np.median(slack)),max=max(slack)))
    serial(ROOT/'summary.json',dict(pairs=pairs,groups={k:summary(v) for k,v in grouped.items()},earlier_slot_stage_readiness=poll,
          switched_earlier_examples=[r for r in grouped['shortened'] if (r['tick_gain'] or 0)>0],
          per_state={s['clip_id']:summary([r for r in grouped['shortened'] if r['route']==s['clip_id']]) for s in design['clips']}))


if __name__ == '__main__':
    main()
