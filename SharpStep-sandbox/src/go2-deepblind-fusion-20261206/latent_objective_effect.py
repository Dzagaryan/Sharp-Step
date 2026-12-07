"""Separate gains from using additional signals from changes to absolute central-image error."""
from choice_cohorts import mapping
from convergence_validation import compare
from selection import digest
from shutter_visibility import rows
from study_data import HERE, write_rows, save_json
from data import read

ROOT = HERE / 'latent-exposure'


def build():
    dest = ROOT / 'central-training-effects.csv'
    pairs = [('center_only', 'time_ordered'), ('center_only', 'order_free'), ('order_free', 'time_ordered')]
    available = [(base, new) for base, new in pairs if all((ROOT/'endpoint-scores'/p/(a+'.csv')).is_file()
                 for p in (base,new) for a in ('rgb','full'))]
    if not available:return []
    files = {(program,arm):ROOT/'endpoint-scores'/program/(arm+'.csv') for pair in available for program in pair for arm in ('rgb','full')}
    hashes = {str(f.relative_to(ROOT)):digest(f) for f in files.values()}
    manifest = ROOT / 'central-training-sources.json'
    if dest.exists() and manifest.exists() and read(manifest)==hashes:return rows(dest)
    data = {}
    for key,file in files.items():
        records = rows(file)
        scores = mapping(records,'center')
        if len(records)!=len(scores) or len(scores)!=1155:raise ValueError(('Invalid central test roster', file))
        data[key] = scores
    table = []
    for base,new in available:
        for arm in ('rgb','full'):
            table.append(dict(base=base,new=new,arm=arm,**compare(data[base,arm],data[new,arm])))
    write_rows(dest,table)
    save_json(manifest,hashes)
    return rows(dest)


if __name__=='__main__':build()
