"""Check fixed-point OpenCV gray exhaustively and compare C rounding/saturation."""
import argparse
import ctypes
from hashlib import sha256
import itertools
import json
from pathlib import Path
import cv2
import numpy as np
import fast_chroma as c

def main(out):
    assert ctypes.CDLL(None).fegetround()==0
    pix=256*256
    rgb=np.empty((256,256,3),'u1')
    gg,bb=np.indices((256,256),dtype='u1')
    rgb[...,1]=gg;rgb[...,2]=bb
    for r in range(256):
        rgb[...,0]=r
        np.testing.assert_array_equal(c.native_gray(rgb),c.reference.gray(rgb))
    levels=[0,1,2,15,63,64,127,128,191,253,254,255]
    colors=np.array(list(itertools.product(levels,repeat=3)),dtype='u1')
    colors=np.ascontiguousarray(np.broadcast_to(colors[:,None,:],(len(colors),256,3)))
    y=np.ascontiguousarray(np.broadcast_to(np.arange(256,dtype='u1'),colors.shape[:2]))
    got=c.recolor(colors,y);expected=c.reference.recolor(colors,y)
    np.testing.assert_array_equal(got,expected)
    np.testing.assert_array_equal(c.reference.gray(got),y)
    rng=np.random.default_rng(400192)
    random_count=0
    for i in range(8):
        color=rng.integers(0,256,(216,384,3),dtype='u1')
        target=rng.integers(0,256,(216,384),dtype='u1')
        np.testing.assert_array_equal(c.recolor(color,target),c.reference.recolor(color,target))
        random_count+=target.size
    yy,xx=np.indices((216,384))
    checker=np.uint8((yy+xx)%2*255)
    stripe=((xx//3)%2*255).astype('u1')
    x=np.stack((checker,stripe,255-checker),axis=2)
    raw_fixtures=[x,255-x,np.full_like(x,0),np.full_like(x,255),rng.integers(0,256,x.shape,dtype='u1'),np.where(xx[...,None]<192,x,255-x),x[::-1],x[:32,:48].copy()]
    output_hash=[]
    for raw in raw_fixtures:
        for ms in (2,8):
            candidate=c.apply(raw,ms);ref=c.reference.apply(raw,ms,'C')
            np.testing.assert_array_equal(ref,candidate)
            output_hash.append(sha256(candidate).hexdigest())
    result=dict(all_rgb_gray_checked=256*pix,edge_luma_pairs=y.size,random_recolor_pairs=random_count,synthetic_full_cases=len(output_hash),synthetic_sha=output_hash,strict_byte_differences=0,round_to_nearest_even=True)
    (out/'synthetic.json').write_text(json.dumps(result,indent=2)+'\n')
    print('synthetic OK',256*pix,y.size,random_count)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=c.HERE);main(a.parse_args().out)
