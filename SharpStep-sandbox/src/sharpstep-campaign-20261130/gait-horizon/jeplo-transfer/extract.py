from pathlib import Path
import sqlite3
import sys
import itertools
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[3];CACHE=ROOT/'cache/jeplo'
sys.path.insert(0,str(ROOT))
from evaluate_real_motion import read_lowstate,message_store
def extract(name):
    db=CACHE/name/'rosbag.db3';store=message_store(CACHE/'msg')
    source,received,vals=read_lowstate(db,store)
    imu=[]
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as co:
        ident,typ=co.execute("select id,type from topics where name='/livox/imu'").fetchone()
        for arrival,blob in co.execute('select timestamp,data from messages where topic_id=? order by timestamp,id',(ident,)):
            m=store.deserialize_cdr(blob,typ);s=m.header.stamp;g=m.angular_velocity
            imu.append((10**9*s.sec+s.nanosec,arrival,g.x,g.y,g.z))
    ns=np.int64(imu[0][0]);src_l=(source-ns)*1.e-9;rx_l=(received-ns)*1.e-9
    src_i=(np.array([v[0] for v in imu],dtype='i8')-ns)*1.e-9;rx_i=(np.array([v[1] for v in imu],dtype='i8')-ns)*1.e-9
    g=np.stack([v[2:] for v in imu])
    assert np.all(np.diff(src_i)>0) and np.all(np.diff(rx_i)>=0)
    assert np.all(np.diff(np.maximum(src_l,rx_l))>=0) and np.all(np.diff(np.maximum(src_i,rx_i))>=0)
    np.savez_compressed(H/(name+'-source.npz'),low_src=src_l,low_rx=rx_l,low=vals,imu_src=src_i,imu_rx=rx_i,imu=g)
if __name__=='__main__':extract(sys.argv[1])
