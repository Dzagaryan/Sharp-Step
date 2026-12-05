from pathlib import Path
import json
import time

import numpy as np


HERE = Path(__file__).resolve().parent
PAIRS = [
    ('gyro_raw', 'base'), ('gyro_raw', 'dis_same_as_gyro'),
    ('gyro_raw', 'gyro_interpolated_same_alpha'), ('gyro_raw', 'gyro_interpolated'),
    ('dis_raw', 'base'), ('gyro_interpolated', 'base'),
    ('oracle_raw', 'gyro_raw'), ('oracle_raw', 'oracle_interpolated_same_alpha'),
]
METRICS = ['rgb', 'crop', 'chroma_rmse', 'first_frame_edge_rmse']
METRICS += [f'{tracker}_{metric}' for tracker in ('standard', 'gaussian') for metric in ('epe','ret')]


def extract(entry, name):
    if name in ('rgb', 'crop'):
        return entry['rgb']['db'][int(name == 'crop')]
    if name in ('chroma_rmse', 'first_frame_edge_rmse'):
        return entry[name]
    tracker, metric = name.split('_')
    return entry['tracks'][tracker]['all'][metric]


def stat(v, draws):
    d = np.asarray(v)
    return dict(mean=float(d.mean()), ci=np.quantile(draws @ d, [.025,.975]).tolist(),
                positive=int(np.sum(d > 0)), n=len(d))


def main():
    worlds = json.loads((HERE/'design.json').read_text())['clips']
    rows = []
    for case in worlds:
        route = case['clip_id']
        starts = json.loads((HERE/'images'/route/'complete.json').read_text())['windows']
        samples = []
        for start in starts:
            file = HERE/'scores'/route/f'{start}.json'
            while not file.exists():
                time.sleep(2)
            result = json.loads(file.read_text())
            assert result['route'] == route and result['start'] == start
            samples.append(result['results'])
        assert len(samples) == 2
        rows.append(samples)
    n = len(rows)
    draws = np.random.default_rng(18021).multinomial(n, [1/n]*n, 12000)/n
    summary = {}
    for light in ('50','200','1000'):
        values = {}
        for arm in rows[0][0][light]:
            values[arm] = {}
            for metric in METRICS:
                v = [np.mean([extract(s[light][arm], metric) for s in route]) for route in rows]
                values[arm][metric] = np.asarray(v)
            mses = [np.mean([s[light][arm]['rgb']['mse'][0] for s in route]) for route in rows]
            values[arm]['pooled_mse'] = np.asarray(mses)
        measured = {a:{k:stat(v, draws) for k,v in m.items() if k != 'pooled_mse'} for a,m in values.items()}
        gains = {}
        for a,b in PAIRS:
            contrast = {}
            for metric in METRICS:
                sign = -1 if metric.endswith(('rmse', 'epe')) else 1
                contrast[metric] = stat(sign*(values[a][metric]-values[b][metric]), draws)
            num, den = values[b]['pooled_mse'], values[a]['pooled_mse']
            contrast['pooled_rgb'] = dict(mean=float(10*np.log10(num.mean()/den.mean())),
                ci=np.quantile(10*np.log10((draws @ num)/(draws @ den)), [.025,.975]).tolist())
            gains[a+'_vs_'+b] = contrast
        summary[light] = dict(methods=measured, gains=gains)
    (HERE/'results.json').write_text(json.dumps(dict(routes=n, windows=sum(map(len,rows)),
        metrics=summary), indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
