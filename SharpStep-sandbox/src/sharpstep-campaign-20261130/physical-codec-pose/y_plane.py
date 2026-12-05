"""Exact central remap through an integer-aligned native-Y subimage, no color upsampling."""
import numpy as np,cv2
class YProjector:
    def __init__(self,cal,crop,side,expand=False):
        x,y=crop;absolute,frac=[a[y:y+216,x:x+384] for a in cal['maps'][side]]
        assert cal['size']==(480,364) and absolute.dtype==np.int16 and absolute.shape==(216,384,2)
        self.lo=absolute.min(axis=(0,1)).astype(int)
        self.hi=absolute.max(axis=(0,1)).astype(int)+2
        assert np.all(self.lo>=0) and np.all(self.hi<cal['size'])
        self.abs=(absolute-self.lo.astype('i2')).copy();self.frac=frac.copy()
        self.size=tuple(self.hi-self.lo)
        self.lut=np.clip(np.rint((np.arange(256)-16)*255/219),0,255).astype('u1') if expand else None
    def __call__(self,y):
        x0,y0=self.lo*4;x1,y1=self.hi*4
        small=cv2.resize(y[y0:y1,x0:x1],self.size,interpolation=cv2.INTER_AREA)
        out=cv2.remap(small,self.abs,self.frac,cv2.INTER_LINEAR)
        return cv2.LUT(out,self.lut) if self.lut is not None else out
