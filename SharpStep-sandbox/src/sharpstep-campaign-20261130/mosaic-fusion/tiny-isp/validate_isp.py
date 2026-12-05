"""Compare the hand-coded fast segment with independent numerical definitions."""
import sys,json,time
import cv2,numpy as np
from layout import *
from tiny import Tiny
sys.path[:0]=[str(D.parent/'endpoint'),str(BASE/'cfa-restoration')]
from experiment import packed
from cfa import mhc,filter_planes,to8
def main():
    rng=np.random.default_rng(95261);q=rng.integers(0,4096,size=(216,384),dtype='u2');raw=packed(q)
    v=np.rint((q.astype('f4')-128)*1.0625).clip(0,4080)/16
    out=[]
    for l,ms in LEVELS:
        for mode,ref in [('mhc',to8(mhc(v))),('wiener',to8(mhc(filter_planes(v,l,ms))))]:
            op=Tiny(mode,l,ms);a=op.process(raw);op.close()
            err=np.abs(a.astype('i2')-ref)
            out.append(dict(light=l,mode=mode,max_lsb=int(err.max()),changed=int((err!=0).sum())))
            assert err.max()<=1
        for mode in ('reg3','reg3edge','reg5','reg5edge'):
            k=int(mode[3]);op=Tiny(mode,l,ms);a=op.process(raw);op.close()
            c=cell(v*16).astype('i2');r=k//2;cc=np.pad(c,((r,r),(r,r),(0,0)),mode='edge')
            lum=np.rint(c.astype('i4').sum(2)/16).astype(int);lum=((c.astype('i4').sum(2)+8)//16)
            pp=np.pad(lum,1,mode='edge');dx=pp[1:-1,2:]-pp[1:-1,:-2];dy=pp[2:,1:-1]-pp[:-2,1:-1]
            ax,ay=abs(dx),abs(dy);turn=np.where(ax+ay<84,0,np.where(2*ay<ax,1,np.where(2*ax<ay,2,np.where(dx*dy>=0,3,4))))
            bins=np.where(lum<256,0,np.where(lum<600,1,2));bins=bins*5+turn if mode.endswith('edge') else bins
            weights=np.load(D/'weights'/f'{l}-{mode}.npy').astype('i4')
            x=rng.integers(0,192,500);y=rng.integers(0,108,500)
            vec=np.concatenate([cc[y+dy,x+dx] for dy in range(k) for dx in range(k)]+[np.full((len(x),1),512)],axis=1).astype('i4')
            ref=np.clip((np.einsum('ij,ijk->ik',vec,weights[bins[y,x]])+8192)//16384,0,255)
            actual=a.reshape(108,2,192,2,3).transpose(0,2,1,3,4).reshape(108,192,12)[y,x]
            np.testing.assert_array_equal(actual,ref);out.append(dict(light=l,mode=mode,tested_values=actual.size,max_lsb=0))
    (D/'arithmetic.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
