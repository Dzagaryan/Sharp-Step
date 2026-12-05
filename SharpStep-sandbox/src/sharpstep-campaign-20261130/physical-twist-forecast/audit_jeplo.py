from pathlib import Path
import sys,sqlite3,json
import numpy as np
H=Path(__file__).resolve().parent;PROJECT=H.parents[2];sys.path.insert(0,str(PROJECT))
from evaluate_real_motion import message_store
STORE=message_store(PROJECT/'cache/jeplo/msg')
doc={}
for db in sorted((PROJECT/'cache/jeplo').glob('*/rosbag.db3')):
 with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as c:
  topics=[dict(topic=k,type=v,count=n) for k,v,n in c.execute('select t.name,t.type,count(*) from topics t join messages m on m.topic_id=t.id group by t.id')]
  ident,typ=c.execute('select id,type from topics where name=?',('/lowstate_stamped',)).fetchone()
  ba=c.execute('select data from messages where topic_id=? limit 1',(ident,)).fetchone()[0]
  m=STORE.deserialize_cdr(ba,typ);pat=np.arange(17,57,dtype='u1');m.wireless_remote=pat
  encoded=bytes(STORE.serialize_cdr(m,typ));i=encoded.index(pat.tobytes());back=i-len(encoded)
  unique=c.execute('select substr(data,?,40), count(*) from messages where topic_id=? group by substr(data,?,40)',(back,ident,back)).fetchall()
  for ba,rec in c.execute('select data,timestamp from messages where topic_id=? and id%997=0',(ident,)):
   np.testing.assert_array_equal(STORE.deserialize_cdr(ba,typ).wireless_remote,np.frombuffer(ba[back:back+40],'u1'))
  mat=np.array([np.frombuffer(b,'u1') for b,n in unique]);n=sum(n for _,n in unique)
  doc[db.parent.name]=dict(channels=topics,n=n,unique_remote_words=len(unique),variable_byte_indices=np.flatnonzero(np.ptp(mat,axis=0)).tolist(),example_40_bytes=mat[0].tolist(),offset_from_end=back,gt_samples=sum(1 for _ in open(db.parent/'gt.txt')))
(H/'jeplo-fields.json').write_text(json.dumps(doc,indent=2)+'\n')
print([(k,v['n'],v['unique_remote_words'],v['variable_byte_indices']) for k,v in doc.items()])
