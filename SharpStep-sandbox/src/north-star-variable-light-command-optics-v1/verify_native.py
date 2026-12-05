"""Independent station scorer on all recorded F8 RAW; compare PSNR on every frame and supported endpoint."""
import numpy as np
from common import HERE,LIVE,read,write
def run(base):
    n=0;w=0;ok=0
    for p in sorted((base/'scores').glob('*.json')):
        ours=read(p)
        station=read(LIVE/'scores'/p.name)['video']
        values=np.asarray(ours['photos']['fixed8']['raw'])
        for col,key in enumerate(('full_db','crop_db')):
            np.testing.assert_array_equal(values[:,col],station['quality_by_frame']['raw'][key])
        n+=len(values)
        for ref in station['windows']:
            row=ours['windows'][ref['first']];assert row['support']==ref['eligible'] and row['detected']==ref['detected'];w+=1
            if row['support']:
                np.testing.assert_array_equal(row['scores']['fixed8']['raw'],[ref['scores']['raw'][k] for k in ('epe','retention')]);ok+=1
    assert n==816
    write(base/'native-score-check.json',dict(raw_PSNR_both_all_frames=n,same_native_windows=w,same_supported_raw_EPE_and_retention=ok))
if __name__=='__main__':
    from argparse import ArgumentParser
    from pathlib import Path
    p=ArgumentParser();p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();run(a.out)
