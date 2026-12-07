"""Find final-stage corrections too small to change even one code value of an RGB8 input."""
import torch
from study_data import HERE, write_rows
from data import read
from screen import SEEDS
from selection import digest
from shutter_visibility import rows

ROOT=HERE/'round4'
DEST=ROOT/'output-precision'


def scores(file):
    values=rows(file)
    by={(r['family'],r['route'],r['frame']):float(r['mse']) for r in values}
    if len(by)!=87 or len(values)!=87:
        raise ValueError(f'Unexpected validation roster in {file}')
    return by


def build():
    index=DEST/'capacity.csv'
    catalog={r['fit']:r for r in rows(index)} if index.is_file() else {}
    for dest in sorted((ROOT/'fits').glob('*-'+str(SEEDS[0]))):
        end=dest/'done.json'
        if not end.is_file() or dest.name in catalog:
            continue
        model=read(end)
        final=dest/f"step-{model['steps']}.pt"
        tensor=torch.load(final,weights_only=True,map_location='cpu')['strength']
        limit=float(127.5*tensor.double().tanh().abs())
        base=scores(dest/'step-0.csv')
        last=scores(final.with_suffix('.csv'))
        if base.keys()!=last.keys():
            raise ValueError('Different RGB frames')
        changed=sum(abs(last[k]-base[k])>1.e-10 for k in base)
        locked=limit<.4999
        if locked and changed:
            raise ValueError(('Integer-output discrepancy',dest,limit,changed))
        catalog[dest.name]=dict(fit=dest.name,arch=model['architecture'],arm=model['arm'],seed=model['seed'],
            selected_step=model['best_step'],final_step=model['steps'],final_bound_rgb8=limit,
            guarantees_same_integer_rgb=int(locked),historical_frames=87,frames_with_changed_mse=changed,
            checkpoint_sha256=digest(final))
    if catalog:
        write_rows(index,[catalog[k] for k in sorted(catalog)])
        return list(catalog.values())
    return []


if __name__=='__main__':
    build()
