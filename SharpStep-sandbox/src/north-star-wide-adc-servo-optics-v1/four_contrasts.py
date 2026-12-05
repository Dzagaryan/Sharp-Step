"""Route-level contrasts on the same four-way intersection with positive meaning better for C8."""
import argparse,json
from pathlib import Path
from aggregate import stat

def calculate(folder):
    rows=[json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))]
    assert len(rows)==3
    arms=['S8','base8','LS']
    out={}
    for arm in arms:
        out[arm]={}
        for key in ('epe','retention','all_epe','all_retention'):
            sign=-1 if 'epe' in key else 1
            vals=[sign*(r['primary']['arms']['C8']['post'][key]['window_mean']-r['primary']['arms'][arm]['post'][key]['window_mean']) for r in rows]
            out[arm][key]=stat(vals)
        for key in ('full','crop8'):
            vals=[r['photo']['C8']['post'][key]['all72']-r['photo'][arm]['post'][key]['all72'] for r in rows]
            out[arm][key]=stat(vals)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args()
    (args.out/'four-contrasts.json').write_text(json.dumps(calculate(args.out/'four'),indent=2)+'\n')
