"""Paired family contrasts of direct controller information at prelabelled strong-motion events."""
from pathlib import Path
import numpy as np

from confirmed_pairs import sources, rows
from data import read
from selection import digest
from study_data import HERE, save_json, write_rows

ROOT = HERE / 'command-events'
EVENTS = ('cmd_near_contact', 'cmd_response', 'impact', 'support_change', 'joint_gap')
COMPARISONS = {'retrained': ('path_sensors', 'native'), 'switch': ('full', 'no_commands'),
               'different_command': ('full', 'donor_command')}


def register():
    dest = ROOT / 'registration.json'
    fixed = {str(p.relative_to(HERE)): digest(p) for p in (ROOT / 'protocol.txt', HERE / 'command_event_contrast.py',
                                                            HERE / 'groups/thresholds.json')}
    if dest.exists():
        if read(dest)['files'] != fixed:
            raise ValueError('Event comparison changed')
        return
    if (HERE / 'round3/freeze.json').exists():
        raise ValueError('Third series already frozen before event registration')
    save_json(dest, dict(files=fixed, primary='retrained/cmd_near_contact', retrospective_series=[1, 2],
                         registered_before_outcomes=[3]))


def key(r):
    return r['family'], r['route'], r['frame']


def compare(stage, method, lock, fp, scores, roster):
    arch = lock['selected']['full']
    arm, mode = COMPARISONS[method]
    source = [[scores / f'{arch}-{t}-{seed}' / (cond+'.csv') for t,cond in ((arm, mode), ('full', 'native'))]
              for seed in lock['seeds']]
    if any(not p.is_file() for run in source for p in run):
        return
    dest = ROOT / f'series-{stage}' / method
    hashes = {str(p.relative_to(HERE)): digest(p) for p in (fp, roster, *(p for run in source for p in run))}
    if (dest/'sources.json').exists() and read(dest/'sources.json') == hashes:
        return
    labels = rows(roster)
    if len(set(map(key,labels))) != len(labels):
        raise ValueError('Duplicate group labels')
    keys = [key(r) for r in labels]
    index = {k:i for i,k in enumerate(keys)}
    data = np.empty((len(keys), len(source), 2))
    for j,run in enumerate(source):
        for k,path in enumerate(run):
            values = rows(path)
            if len(values) != len(keys) or {key(r) for r in values} != index.keys():
                raise ValueError(('Prediction roster mismatch', path))
            data[[index[key(r)] for r in values], j, k] = [float(r['mse']) for r in values]
    strong = np.array([r['strong'] == '1' for r in labels])
    fam = np.array([r['family'] for r in labels])
    route = np.array([r['route'] for r in labels])
    families = np.unique(fam[strong])
    results = []
    per_family = []
    for name in EVENTS:
        event = np.array([r[name] == '1' for r in labels])
        inside, outside = strong & event, strong & ~event
        common = np.intersect1d(fam[inside], fam[outside])
        if len(common) < 2:
            continue
        masks = [m & np.isin(fam, common) for m in (inside, outside)]
        values = np.stack([[data[m & (fam == f)].mean(0) for m in masks] for f in common])
        for fi,f in enumerate(common):
            for gi,mask in enumerate(masks):
                for si,seed in enumerate(lock['seeds']):
                    lo,hi = values[fi,gi,si]
                    per_family.append(dict(event=name,inside=int(gi==0),family=f,seed=seed,
                                           frames=int((mask & (fam==f)).sum()),mse_before=lo,mse_after=hi))
        def effects(v):
            gain = 100 * (1 - v[...,1] / v[...,0])
            return np.stack((gain[...,0], gain[...,1], gain[...,0] - gain[...,1]), axis=-1)
        rng = np.random.default_rng(126206)
        draw = rng.integers(len(common), size=(20000,len(common)))
        seed_draw = rng.integers(len(source), size=(len(draw),len(source)))
        point = effects(values.mean((0,2)))
        boot = effects(values.mean(2)[draw].mean(1))
        cross = values.transpose(0,2,1,3)[draw[:,:,None],seed_draw[:,None,:]].mean((1,2))
        low, high = np.quantile(boot, (.025,.975), axis=0)
        cl,ch = np.quantile(effects(cross)[:,-1],(.025,.975))
        results.append(dict(event=name,families=len(common),omitted_families=len(families)-len(common),
                            event_frames=int(masks[0].sum()),other_frames=int(masks[1].sum()),
                            event_routes=len(np.unique(route[masks[0]])),other_routes=len(np.unique(route[masks[1]])),
                            gain_event=point[0],event_low=low[0],event_high=high[0],
                            gain_other=point[1],other_low=low[1],other_high=high[1],
                            difference_pp=point[2],low_pp=low[2],high_pp=high[2],crossed_low_pp=cl,crossed_high_pp=ch))
    if results:
        write_rows(dest/'family-seed.csv', per_family)
        write_rows(dest/'events.csv', results)
        save_json(dest/'sources.json', hashes)


def build():
    register()
    for stage in (1, 2, 3):
        file, scores, roster = sources(stage)
        if file.is_file() and roster.is_file():
            for method in COMPARISONS:
                compare(stage,method,read(file),file,scores,roster)


def paragraph(stage, num):
    source = ROOT / f'series-{stage}/retrained/events.csv'
    if not source.is_file():return ''
    record = next((r for r in rows(source) if r['event']=='cmd_near_contact'),None)
    if record is None:return ''
    def show(k):return num(float(record[k]),3)
    return ('<p>Смена команды рядом с контактом лапы. Среди сильных кадров '+record['event_frames']+
            ' попали в эту группу, '+record['other_frames']+' — в остальные, обе группы представлены в '+
            record['families']+' семействах. Выигрыш команд сверх картинки, траектории и сырых датчиков составил '+
            show('gain_event')+'% и '+show('gain_other')+'% соответственно. Разность равна '+show('difference_pp')+
            ' п. п. ['+show('low_pp')+'; '+show('high_pp')+'].</p>')


if __name__ == '__main__':
    build()
