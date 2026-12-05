import cv2
import numpy as np

y,x=np.indices((216,384),dtype="f4")
GRID=np.stack((x,y),axis=2)

class History:
    def __init__(self):
        self.previous=None
        self.average=None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.flow.setFinestScale(1)

    def update(self,image,photons):
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,(192,108),interpolation=cv2.INTER_AREA)
        if self.previous is None:
            value=image
        else:
            motion=self.flow.calc(small,self.previous,None)
            coords=GRID+2*cv2.resize(motion,(384,216),interpolation=cv2.INTER_LINEAR)
            aligned=cv2.remap(self.average,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            difference=cv2.blur(cv2.absdiff(gray,cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)),(3,3)).astype("f4")
            # Under the known shot/read model this squared gray scale controls rejection.
            variance=36.+255.*gray.astype("f4")/photons+9.*(255./photons)**2
            confidence=.67*variance/(variance+difference*difference)
            valid=(coords[...,0]>=0)&(coords[...,0]<=383)&(coords[...,1]>=0)&(coords[...,1]<=215)
            confidence*=valid
            value=np.rint(image+(aligned.astype("f4")-image)*confidence[...,None]).clip(0,255).astype("u1")
        self.previous=small
        self.average=value
        return value
