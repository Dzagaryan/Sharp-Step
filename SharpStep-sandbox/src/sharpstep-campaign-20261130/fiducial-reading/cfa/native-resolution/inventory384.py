"""Causal multi-window tag36h11 reader on 384x216 RGGB12, using the project's existing optics."""
from pathlib import Path
import cv2,numpy as np,sys,importlib.util

HERE=Path(__file__).resolve().parent
FID=HERE.parents[1]
sys.path.insert(0,str(FID))
from cheap import Quick
from reader import polygon,output,flow,unwrap,decode,MEM

def _module(name):
    p=FID.parent/'cfa-restoration'/'raw_camera'/(name+'.py')
    spec=importlib.util.spec_from_file_location('inventory384_'+name,p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

MOSAIC=_module('mosaic')
History=_module('history').History

class Inventory384:
    def __init__(self):
        self.detector=Quick('1.5_2_1')
        p=self.detector.det.getDetectorParameters()
        p.adaptiveThreshWinSizeMin=5;p.adaptiveThreshWinSizeMax=9;p.adaptiveThreshWinSizeStep=4
        self.detector.det.setDetectorParameters(p)
        self.reset()

    def reset(self):
        self.history=History();self.prior={};self.gray=None;self.center=None

    def process(self,raw,center_s,electrons_per_8ms,exposure_ms):
        if raw.shape!=(216,384) or raw.dtype!=np.uint16 or raw.max()>4095:
            raise ValueError('Expected unpacked uint16 384x216 RGGB12.')
        if not np.isfinite([center_s,electrons_per_8ms,exposure_ms]).all() or min(electrons_per_8ms,exposure_ms)<=0:
            raise ValueError('Provide finite time, positive exposure and a positive electron calibration.')
        if self.center is not None and center_s<=self.center:raise ValueError('Exposure centers must increase within the stream.')
        a=MOSAIC.to8((raw.astype('f4')-128)*(255./3840))
        v=MOSAIC.to8(MOSAIC.mhc(MOSAIC.filter_planes(a,electrons_per_8ms,exposure_ms)))
        image=self.history.update(v,electrons_per_8ms*exposure_ms/8)
        g=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        reads=self.detector.step(image)
        now={r['id']:(polygon(r['corners']),0) for r in reads}
        out=[output(i,q,'opencv') for i,(q,_) in now.items()]
        for ident,(q,age) in self.prior.items():
            if ident in now or age>=2:continue
            nxt=flow(self.gray,g,q)
            if nxt is None:continue
            a,b=unwrap(g,nxt),unwrap(self.gray,q)
            if a is None or b is None:continue
            hit=decode((a+b)*.5,2)
            if hit is None or hit[:2]!=(ident,0) or ((a>.5)!=MEM[ident]).sum()>4:continue
            out.append(output(ident,nxt,'checked_lk'));now[ident]=(nxt,age+1)
        self.gray=g;self.prior=now;self.center=float(center_s)
        return out
