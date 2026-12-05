import json
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
from common import HERE,CACHE,write,meta

def main():
    path=CACHE/'short/img_left.mp4'
    raw=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets',
       '-show_entries','packet=pts_time,dts_time,flags','-of','json',str(path)]))['packets']
    p=np.array([[float(r['pts_time']),float(r['dts_time'])] for r in raw])
    assert np.max(abs(p[:,0]-p[:,1]))==0 and np.max(abs(p[:,0]-np.arange(len(p))*.01))<.000001
    modes={}
    for path in sorted((HERE/'runs').glob('*/frontend.json')):
        f=json.loads(path.read_text());m=meta(f['tag']);r=json.loads((path.parent/'received.json').read_text())
        frames={x[0]:x for x in f['frames']};seen=set()
        row_min=1e12;rx_min=1e12;inrange=True
        for tick,arm,rev,ident,j,T,late,x,y,rx,ry,wz in r:
            assert (tick,arm,rev) not in seen;seen.add((tick,arm,rev))
            assert frames[j][2]==ident and T==f['ticks'][tick] and abs(wz)<=.6
            if f['mode'].startswith('actual'):
                lead=T-f['actual_cutoff'][f'{tick}/{rev}'] if f['mode']=='actualCausal' else (.004,.001)[rev]
                assert T in m['ticks'][np.searchsorted(m['ticks'],T):np.searchsorted(m['ticks'],T)+1]
            else:lead=(.010,.0025)[rev]
            row_min=min(row_min,(T-lead-frames[j][1]-m['row']*(frames[j][3][1]-m['center']))*1000)
            rx_min=min(rx_min,(T-lead-frames[j][-1])*1000)
        assert rx_min>=-.00002
        if row_min<0:inrange=False
        modes.setdefault(f['mode'],[]).append(dict(name=path.parent.name,packets=len(r),physical_row_before_cut=inrange,
            min_row_prior_ms=row_min,min_state_receipt_prior_ms=rx_min))
    write(HERE/'audit.json',dict(source_packets=len(p),go_pts_eq_dts=True,go_cfr_100=True,
              chunks=sum(map(len,modes.values())),wire_bytes=struct.calcsize('<IIBBiidQ7d'),modes=modes))

if __name__=='__main__':main()
