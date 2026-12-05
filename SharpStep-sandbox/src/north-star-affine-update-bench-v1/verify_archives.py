"""Future-truncation and signed historical pointwise comparison, outside timing."""
from pathlib import Path
import argparse
import hashlib
import json

import cv2
import numpy as np
from data import BASE, dataset, Stock, write
from fast_tracker import PointTracker

def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def main(out):
    cv2.setNumThreads(1)
    rows=[]
    for data in dataset():
        case=json.loads((BASE/'scores'/(data['clip']+'.json')).read_text())['cases'][{'F8':'photon8'}.get(data['arm'],data['arm'])]
        assert list(map(checksum,data['rgb']))==case['RGB_sha']
        expect=case['methods']['local_affine']
        expected_xy=np.asarray(expect['track_xy'],dtype='f4')
        expected_labels=np.asarray(expect['labels'],dtype='U8')
        init=data['xy'];frames=data['gray'];hashes=[]
        with PointTracker(frames[0],init,workers=4) as tracker:
            for i,image in enumerate(frames[1:]):
                xy,valid,labels=tracker.advance(image)
                assert xy.tobytes()==expected_xy[i].tobytes() and labels.tobytes()==expected_labels[i].tobytes()
                assert valid.tobytes()==(expected_labels[i]!='lost').tobytes()
                hashes.append(checksum(xy)+checksum(labels)+checksum(valid)+checksum(tracker.linear))
        with PointTracker(frames[0],init,workers=4) as truncated:
            for i,image in enumerate(frames[1:7]):
                xy,valid,labels=truncated.advance(image)
                assert hashes[i]==checksum(xy)+checksum(labels)+checksum(valid)+checksum(truncated.linear)
        rows.append(dict(clip=data['clip'],arm=data['arm'],points=len(init),frames=len(frames),prefix_updates=6))
    rng=np.random.default_rng(1901)
    source=rng.integers(0,256,(216,384),'u1')
    translated=[np.roll(source,(0,i),axis=(0,1)) for i in range(7)]
    p=np.array([[132,112]],'f4')
    stock=Stock.PointTracker(translated[0],p)
    with PointTracker(translated[0],p,workers=4) as tested:
        for image in translated[1:]:
            a=stock.advance(image);b=tested.advance(image)
            assert all(x.tobytes()==y.tobytes() for x,y in zip(a,b))
            assert b[1][0]
    write(out,dict(archived=rows,rgb_hashes=sum(x['frames'] for x in rows),
                  archived_outputs=sum(x['points']*(x['frames']-1) for x in rows),
                  past_prefix_repeated=sum(x['prefix_updates'] for x in rows),
                  translated_singleton_steps=len(translated)-1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
