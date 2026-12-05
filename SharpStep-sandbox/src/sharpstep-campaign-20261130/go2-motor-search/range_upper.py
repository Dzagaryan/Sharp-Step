"""Descriptive capture geometry on previously opened TEST. This does not select the new budget."""
from windows import *
def main():
    vals={r:[] for r in (2,4,6,12)}
    for w in windows('test'):
        with np.load(BASE/'traces/50'/f"{w['j']}.npz") as z:
            i=z['verified'];y=z['observed']
            if not len(y):continue
            for r in vals:
                # The actual centre can be subpixel. Half a grid cell on both edges is included.
                vals[r].append([float(100*np.mean(np.max(np.abs(z['pred_'+a][i]-y),axis=1)<=r+.5)) for a in ('pixel_sensor','pixel_current','angular_sensor','individual','hold')])
    write(HERE/'previous-capture-range.json',dict(controls=['opt_sensor','opt_current','angular_sensor','individual','hold'],percent={r:np.mean(v,0).tolist() for r,v in vals.items()}))
if __name__=='__main__':main()
