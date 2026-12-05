"""Small CPU reader for one 384x216 linear-RGB camera and a fixed 20-ms acquisition."""
import ctypes
import importlib.util
from pathlib import Path
import cv2
import numpy as np
from cheap import Quick
from reader import MEM,flow,unwrap,decode,polygon,output
ROOT=Path(__file__).resolve().parent
PORTABLE=ROOT.parent/'fast-restoration'/'portable'
def _history():
 spec=importlib.util.spec_from_file_location('inventory_optical_history',PORTABLE/'history.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.History()
class InventoryReader:
 def __init__(self,max_corrections=0):
  if max_corrections not in (0,2):raise ValueError('Supported birth correction radius is 0 or 2')
  self.corrections=max_corrections
  self.lib=ctypes.CDLL(str(PORTABLE/'libphoton.so'))
  cimg=np.ctypeslib.ndpointer('u1',3,flags='C_CONTIGUOUS')
  self.lib.columns.argtypes=[cimg,ctypes.c_float,ctypes.c_float,cimg,ctypes.c_int,ctypes.c_int,ctypes.c_int]
  self.lib.columns.restype=None
  self.detector=Quick(f'1.5_{max_corrections}_1')
  self.reset()
 def reset(self):
  self.history=_history();self.records={};self.previous=None;self.time=None
 def step(self,rgb,center_s,electrons_per_8ms):
  if rgb.shape!=(216,384,3) or rgb.dtype!=np.uint8:raise ValueError('Expected 384x216 linear RGB8')
  if not np.isfinite([center_s,electrons_per_8ms]).all() or electrons_per_8ms<=0:raise ValueError('Invalid timestamp or light calibration')
  if self.time is not None and center_s<=self.time:raise ValueError('Time must increase within the camera stream')
  dose=electrons_per_8ms*2.5;scale=255/dose;clean=np.empty((216,384,3),'u1')
  self.lib.columns(np.ascontiguousarray(rgb),scale,9*scale**2,clean,216,384,1)
  fused=self.history.update(clean,dose);current=cv2.cvtColor(fused,cv2.COLOR_RGB2GRAY)
  reads=self.detector.step(fused);keep={r['id']:(polygon(r['corners']),0) for r in reads}
  for ident,(old,age) in self.records.items():
   if ident in keep or age>=2:continue
   new=flow(self.previous,current,old)
   if new is None:continue
   a=unwrap(current,new);b=unwrap(self.previous,old)
   if a is None or b is None:continue
   match=decode((a+b)*.5,2)
   if match is None or match[:2]!=(ident,0) or ((a>.5)!=MEM[ident]).sum()>4:continue
   reads.append(output(ident,new,'lk_two_cells'));keep[ident]=(new,age+1)
  self.records=keep;self.previous=current;self.time=center_s
  return reads
