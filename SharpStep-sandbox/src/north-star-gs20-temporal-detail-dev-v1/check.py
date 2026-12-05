"""Verify fixed points and known rejection regions for the exact output RGB under synthetic disocclusions."""
import json
from pathlib import Path
import cv2
import numpy as np
from detail import DetailTransfer

def main():
    cv2.setNumThreads(1)
    h,w=216,384;zero=np.zeros((5,6),'f4');rng=np.random.default_rng(16401)
    im=rng.integers(0,256,(h,w,3),dtype='u1')
    # Directly exercise the third-party map protocol with a known exposed and rejected region.
    yy,xx=np.indices((h,w),'f4');identity=np.dstack((xx,yy));sure=(xx<192)
    model=DetailTransfer();first,_=model.restore(im,.1,zero);np.testing.assert_array_equal(first,im)
    model.pose.align=lambda *args:(identity,sure)
    current=cv2.GaussianBlur(im,(7,7),2)
    out,stat=model.restore(current,.1+1/30,zero)
    np.testing.assert_array_equal(out[:,191:],current[:,191:]);assert stat['changed']>0
    model.pose.align=lambda *args:(identity,np.zeros((h,w),bool))
    rejected,_=model.restore(im,.1+2/30,zero);np.testing.assert_array_equal(rejected,im)
    steady=DetailTransfer()
    steady0,_=steady.restore(im,.1,zero);steady.pose.align=lambda *args:(identity,np.ones((h,w),bool))
    out,s=steady.restore(im,.1+1/30,zero);np.testing.assert_array_equal(out,steady0)
    dest=Path(__file__).resolve().parent/'synthetic.json'
    dest.write_text(json.dumps(dict(cold_exact=True,constant_input_identity=True,fully_rejected_exact=True,eroded_footprint_exact=True,
                                   nonzero_transfer_on_valid_region=stat['changed']),indent=2)+'\n')
if __name__=='__main__':main()
