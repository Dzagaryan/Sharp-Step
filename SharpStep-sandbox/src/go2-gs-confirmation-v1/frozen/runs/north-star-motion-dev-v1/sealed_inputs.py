"""Publish causal GS20 inputs for the joint scorer without opening pose GT or image data."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import HERE, SPAN, features, predict, streams
from gs_predict import PACKAGE, OUT

ALLOWED=('time_s','reference_s','imu','joints','contacts_n','body_command_m_s_rad_s','joint_target_issued_rad',
         'body_command_available_s','body_command_issued_s','joint_target_available_s','joint_target_issued_s')


def prepare(clip):
    with np.load(PACKAGE/'motion'/f'{clip}.npz',allow_pickle=False) as source:
        z={k:a[None] if (a:=source[k]).ndim>=2 else a for k in ALLOWED}
    centers=z['reference_s'];channel=streams(z,0,'nominal');close=centers+.010
    assert np.allclose(np.diff(centers),1/30)
    outputs={'ref_s':centers,'ready_s':close,'relative_time_s':SPAN,'frame_id':np.arange(len(centers),dtype=np.int32)}
    for wait in (0,.025):
        # Censor availability beyond the actual recording boundary for late decisions.
        # The caller waits to the nominal deadline even if no more packets arrive.
        cutoff=close+wait
        history_lags={'imu':.2,'stance':.12,'joint':.12,'cmd':.2,'target':.12}
        valid=cutoff>=max(c[0][0]+history_lags[name] for name,c in channel.items())-1e-12
        features_at_cut,prior=features(channel,cutoff[valid]);suffix='_wait25' if wait else ''
        outputs['wait25_history_valid' if wait else 'history_valid']=valid
        for mode in (('S_joint',) if wait else ('gyro','S_joint','C_joint')):
            field=mode+suffix
            outputs[field]=np.zeros((len(centers),5,6),np.float32)
            if mode=='gyro':y=prior
            else:
                with np.load(HERE/f'model-nominal-{mode}.npz',allow_pickle=False) as head:
                    y=predict(head,features_at_cut[mode],prior)
            outputs[field][valid]=y
        if wait: outputs['wait25_ready_s']=cutoff
    return outputs


def release(split):
    clips=[r['clip_id'] for r in json.loads((PACKAGE/'design.json').read_text())['clips'] if r['split']==split]
    # Keep diagnostic and joint freeze inputs separate to preserve all old validation hashes.
    dest=HERE/'joint-inputs';dest.mkdir(exist_ok=True)
    for clip in clips:
        arrays=prepare(clip)
        old=OUT/f'{clip}.npz'
        if old.is_file():
            with np.load(old,allow_pickle=False) as existing:
                for name in existing: np.testing.assert_array_equal(existing[name],arrays[name])
        tmp=dest/f'{clip}.partial'
        with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
        tmp.replace(dest/f'{clip}.npz')
        if split=='test' and not old.exists():
            old.hardlink_to(dest/f'{clip}.npz')
    print(split,len(clips),dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['train','validation','test'])
    release(parser.parse_args().split)
