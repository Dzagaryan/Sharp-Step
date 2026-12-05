"""Timed, byte-checked complete ADC-to-point processing and fixed motor clock replay."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / 'north-star-point-time-native-confirm-v1'
sys.path[:0] = [str(HERE.parent / d) for d in ('north-star-readout-bench-v1',
                'north-star-affine-native-point-dev-v1','north-star-observed-light-pre-v1',
                'north-star-frame-preparation-capacity-v1')]
from optimized import filter_rgb_exact
from point import Consumer
from light_policy import observe
from analyze import first_poll_for_frames, p95

variants = ('legacy', 'serial', 'bands')
tone = ctypes.CDLL(str(HERE.parent/'north-star-current-adc-dev-v1/tone.so')).tone
P = ctypes.c_void_p
tone.argtypes = [P,P,ctypes.c_int,ctypes.c_double]
tone.restype = ctypes.c_int
split = ctypes.CDLL(str(HERE/'bands.so')).full_bands
split.argtypes = [P,P,ctypes.c_float,ctypes.c_float,ctypes.c_int,ctypes.c_int,ctypes.c_int]
split.restype = None


def read(p):
    return json.loads(p.read_text())


def measure_variant(adc, expected_raw, expected_rgb, events, variant, threads):
    tracker = Consumer(True)
    rows = []
    for i, (codes, event) in enumerate(zip(adc, events['frames'], strict=True)):
        start = time.perf_counter_ns()
        raw = np.empty(codes.shape, 'u1')
        white = tone(codes.ctypes.data, raw.ctypes.data, raw.shape[0]*raw.shape[1], 180.)
        if variant == 'legacy':
            obs = observe(raw, 8)
        if variant == 'bands':
            rgb = np.empty_like(raw)
            coefficient = 255./white
            split(raw.ctypes.data, rgb.ctypes.data, coefficient, 9.*coefficient**2, *raw.shape[:2], threads)
        else:
            rgb = filter_rgb_exact(raw, white, 8)
        packet = rgb.tobytes()
        published = time.perf_counter_ns()
        local = np.frombuffer(packet, 'u1').reshape(216,384,3).copy()
        point = tracker.eat(i, local)
        done = time.perf_counter_ns()
        if variant != 'legacy':
            obs = observe(raw, 8)
        end = time.perf_counter_ns()
        np.testing.assert_array_equal(raw, expected_raw[i])
        np.testing.assert_array_equal(local, expected_rgb[i])
        assert white == event['white'] and point == event['worker']['point']
        np.testing.assert_allclose(obs, [event['log_estimate'],event['green']], atol=1e-9, rtol=0)
        rows.append(dict(frame=i, photo_ms=(published-start)/1e6, point_ms=(done-published)/1e6,
                         necessary_ms=(done-start)/1e6, total_ms=(end-start)/1e6))
    return rows


def replay(rows, events, epoch):
    acts = events['acts']
    old = {a['selected']:a['tick'] for a in acts if a['selected'] is not None}
    result = {}
    for key in ('photo_ms','necessary_ms'):
        delivery = [f['noise']['adc_ready_s'] + r[key]/1000 for f,r in zip(events['frames'],rows)]
        sel = first_poll_for_frames(delivery, acts)
        result[key] = [dict(frame=i, tick=sel.get(i), measured_tick=old[i],
                         age=None if i not in sel else (acts[sel[i]]['applied_host']-(epoch+(i+.5)/30))*1000)
                       for i in range(60)]
    return result


def main(out, threads):
    cv2.setNumThreads(1)
    d = read(NATIVE/'design.json')
    cuts = [c['clip_id'] for c in d['clips']]
    out_rows = {}
    for index, clip in enumerate(cuts):
        path = NATIVE/'cases'/(clip+'-ready-GI')
        events = read(path/'events.json')
        with np.load(path/'wall-clock.npz') as z:
            epoch = float(z['epoch'])
        adc = np.load(path/'vision/adc14.npy')  # preload pages before timing
        with np.load(path/'vision/frames.npz') as z:
            raw, photo = z['raw'], z['enhanced']
        # Identical, real first-frame warmup for the three implementations.
        for mode in variants:
            measure_variant(adc[:1],raw[:1],photo[:1],{'frames':events['frames'][:1]},mode,threads)
        order = variants[index % 3:] + variants[:index % 3]
        out_rows[clip] = {}
        for mode in order:
            rows = measure_variant(adc,raw,photo,events,mode,threads)
            out_rows[clip][mode] = dict(durations=rows, clock=replay(rows,events,epoch))
    primary = cuts[:-1]
    assert len(primary)==6 and 'repeat' in cuts[-1]
    totals = {}
    for mode in variants:
        rows = [v for c in primary for v in out_rows[c][mode]['durations'][:60]]
        total = {key:p95([r[key] for r in rows]) for key in ('photo_ms','point_ms','necessary_ms','total_ms')}
        for key in ('photo_ms','necessary_ms'):
            points = [r for c in primary for r in out_rows[c][mode]['clock'][key]]
            total['clock_'+key] = dict(earlier=sum(r['tick'] is not None and r['tick']<r['measured_tick'] for r in points),
                later=sum(r['tick'] is not None and r['tick']>r['measured_tick'] for r in points),
                received=sum(r['tick'] is not None for r in points),p95_age_ms=p95([r['age'] for r in points]))
        totals[mode]=total
    out.write_text(json.dumps(dict(affinity=sorted(os.sched_getaffinity(0)),thread_count=threads,places=os.getenv('OMP_PLACES'),
                summary=totals,cases=out_rows),allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--threads',type=int,default=4)
    a=parser.parse_args()
    main(a.output,a.threads)
