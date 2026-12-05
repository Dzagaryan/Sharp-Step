from fast_simple import *
from samples import SRC,write
from cfa import mosaic
def main():
    import os
    os.sched_setaffinity(0,{7});cv2.setNumThreads(1)
    with np.load(SRC/'images/0001/38.npz') as z:imgs=z['raw_1000_8'][-12:]
    v=np.stack([mosaic(i) for i in imgs]);ref=[to8(mhc(filter_planes(a,1000,8))) for a in v]
    expected=np.stack([ev.previous.restore_color(a) for a in ev.build(ref,1000)['four_detail']]);g=Detail();actual=np.stack([g.update(a,1000,8) for a in v])
    diff=abs(actual.astype(int)-expected)
    write(HERE/'simple-check.json',dict(max_code=int(diff.max()),different=int((diff>0).sum()),n=int(diff.size),mean_abs=float(diff.mean())))
    assert diff.max()<=1 and diff.mean()<.0001
if __name__=='__main__':main()
