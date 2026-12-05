"""Identify first exposed, optically distinguishable and motor-accepted event frames."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

def main():
    design = read(ROOT/'design.json')
    out = {}
    for route,branch in design['assignments']:
        s = next(v for v in design['clips'] if v['clip_id']==route)
        event = s['signal_s']
        out[route] = {}
        for arm in design['arms']:
            basedir = ROOT/'cases'
            stop = basedir/f'{route}-{branch}-{arm}-stop'
            go = basedir/f'{route}-{branch}-{arm}-go'
            sr = read(stop/'vision/camera.json')['frames']
            gr = read(go/'vision/camera.json')['frames']
            brake = read(stop/'controller.json')['actual_stop_write']
            motor_time = brake['native_s'] if brake else np.inf
            ids = [r['frame_id'] for r in sr if r['close_s']<=motor_time+1e-8]
            with np.load(stop/'vision/exposure-clock.npz') as aa, np.load(go/'vision/exposure-clock.npz') as bb:
                sf = aa['subframe_native_s']
                np.testing.assert_array_equal(sf[ids], bb['subframe_native_s'][ids])
            with np.load(stop/'vision/centers.npz') as aa, np.load(go/'vision/centers.npz') as bb:
                for key in ('position_m','rotation'):
                    np.testing.assert_array_equal(aa[key][ids], bb[key][ids])
            with np.load(stop/'vision/motor-rgb.npz') as aa, np.load(go/'vision/motor-rgb.npz') as bb:
                # Whether or not delivered by the old first motor action, the bytes for a physical
                # exposure ending before it can be compared once received at their own motor ticks.
                ai,bi=[x['frame_id'].tolist() for x in (aa,bb)]
                ids=[i for i in ids if i in ai and i in bi]
                a=aa['enhanced_rgb'][[ai.index(i) for i in ids]];b=bb['enhanced_rgb'][[bi.index(i) for i in ids]]
            info=[]
            for k,i in enumerate(ids):
                changed = int(np.any(a[k]!=b[k],axis=-1).sum())
                after_samples = int(np.sum(sf[i]>=event))
                if not after_samples:
                    assert changed==0,(route,arm,i,changed)
                info.append(dict(frame=i,open_ms=1000*(sr[i]['open_s']-event),close_ms=1000*(sr[i]['close_s']-event),
                    world_red_samples=after_samples,changed_full_pixels=changed,decision=sr[i]['decision'],
                    matched_go_decision=gr[i]['decision'],red_component=sr[i]['red_component_px']))
            after=next((r for r in info if r['world_red_samples']),None)
            changed=next((r for r in info if r['changed_full_pixels']),None)
            first=next((r for r in info if r['decision']=='stop'),None)
            assert (first['frame'] if first else None)==(brake['frame_id'] if brake else None)
            close=next((r for r in info if r['frame']==s['signal_frame']),None)
            out[route][arm]=dict(first_exposed=after,first_rgb_change=changed,first_recognized=first,
                paired_signal_frame=close,motor_time_s=None if brake is None else motor_time,
                matched_prefix_observed_frame_count=len(info))
    (ROOT/'event-response.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    main()
