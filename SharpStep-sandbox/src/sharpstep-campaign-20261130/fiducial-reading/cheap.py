"""Small compute-bounded variant of the ordinary OpenCV square detector."""
import cv2,numpy as np
from reader import DICT,polygon,output
CONFIG=['stock','1_0_2','1_2_1','1_2_2','1.5_0_2','1.5_2_1','1.5_2_2']
class Quick:
 def __init__(self,mode):
  d=cv2.aruco.DetectorParameters();self.scale=1.;bits=0
  if mode!='stock':
   ss,bb,ww=mode.split('_');self.scale=float(ss);bits=int(bb)
   d.adaptiveThreshWinSizeMin=9;d.adaptiveThreshWinSizeMax=9 if ww=='1' else 25;d.adaptiveThreshWinSizeStep=16;d.adaptiveThreshConstant=4
   d.minMarkerPerimeterRate=.025;d.maxMarkerPerimeterRate=2.;d.minDistanceToBorder=2;d.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX;d.cornerRefinementWinSize=3;d.cornerRefinementMaxIterations=15;d.cornerRefinementMinAccuracy=.03;d.errorCorrectionRate=1.
  self.det=cv2.aruco.ArucoDetector(cv2.aruco.Dictionary(DICT.bytesList.copy(),6,bits),d)
 def step(self,im):
  g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
  if self.scale!=1.:g=cv2.resize(g,None,fx=self.scale,fy=self.scale,interpolation=cv2.INTER_CUBIC)
  cs,ids,_=self.det.detectMarkers(g)
  return [] if ids is None else [output(i,(polygon(q)+.5)/self.scale-.5,'opencv_quick') for i,q in zip(ids.ravel(),cs)]
